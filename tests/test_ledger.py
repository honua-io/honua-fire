"""Tests for the append-only hash-chained workspace ledger (rule R7)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from honua_fire.claims import CheckResult, CheckStatus, Claim, Exposure, build_claim
from honua_fire.contract import (
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
)
from honua_fire.ledger import (
    GENESIS,
    KINDS,
    Entry,
    LedgerError,
    check_recorded,
    claim_digest,
    contains_head,
    declare,
    exposure,
    parse_ledger,
    read_ledger,
    record_look,
    record_prior,
    record_result,
)
from honua_fire.predictions import PredictionSet, TruthSet, make_predictions, make_truth
from honua_fire.stats import compare
from honua_fire.workspace import open_workspace

_T0 = datetime(2026, 7, 1, 12, 0, 0, 123456, tzinfo=UTC)
_CLUSTERS = ("fire:c1", "fire:c2", "fire:c3", "fire:c4", "fire:c5", "fire:c6")


def _indep_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _indep_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _indep_line(
    seq: int,
    ts: str,
    kind: str,
    contract_digest: str | None,
    payload: dict[str, Any],
    prev: str,
) -> tuple[str, str, dict[str, Any]]:
    body: dict[str, Any] = {
        "seq": seq,
        "ts": ts,
        "kind": kind,
        "contract_digest": contract_digest,
        "payload": payload,
        "prev": prev,
    }
    line_hash = _indep_sha256(_indep_json(body))
    doc = {**body, "hash": line_hash}
    return _indep_json(doc), line_hash, doc


def _make_contract(
    *,
    contract_id: str = "c-1",
    cluster_ns: str = "fire",
    clusters: tuple[str, ...] = _CLUSTERS,
    supersedes: str | None = None,
    question: str = "Does candidate reduce RMSE?",
    timing: TimingMode = TimingMode.FORECAST,
) -> Contract:
    c_digest = _indep_sha256(_indep_json(sorted(set(clusters))))
    return Contract(
        schema_version="honua.fire.contract.v2",
        contract_id=contract_id,
        study_id="study-1",
        question=question,
        unit=Entity(namespace="station", description="station-hour"),
        cluster=Entity(namespace=cluster_ns, description="fire cluster"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.RMSE, units="degC"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6),
        timing=Timing(mode=timing),
        split=Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=c_digest),
        status=Status.CONFIRMATORY,
        supersedes=supersedes,
    )


def _make_preds(
    *,
    run_id: str = "run-1",
    clusters: tuple[str, ...] = _CLUSTERS,
    offset: float = 0.0,
) -> PredictionSet:
    uids: list[str] = []
    cids: list[str] = []
    arms: list[str] = []
    valids: list[datetime] = []
    vals: list[float] = []
    for i, cid in enumerate(clusters):
        for arm, val in (("cand", 1.0 + i * 0.1 + offset), ("base", 2.0 + i * 0.1)):
            uids.append(f"station:u{i}")
            cids.append(cid)
            arms.append(arm)
            valids.append(_T0)
            vals.append(val)
    return make_predictions(
        {"unit_id": uids, "cluster_id": cids, "arm": arms, "valid_at": valids, "prediction": vals},
        units="degC",
        synthetic=False,
        run_id=run_id,
    )


def _make_truth(
    *,
    clusters: tuple[str, ...] = _CLUSTERS,
    shift: float = 0.0,
) -> TruthSet:
    return make_truth(
        {
            "unit_id": [f"station:u{i}" for i in range(len(clusters))],
            "cluster_id": list(clusters),
            "truth": [1.0 + i * 0.1 + shift for i in range(len(clusters))],
        },
        units="degC",
        synthetic=False,
        label_version="v1",
    )


def _make_claim(contract: Contract, preds: PredictionSet, truth: TruthSet) -> Claim:
    comp = compare(contract, preds, truth)
    checks = tuple(
        CheckResult(check=name, status=CheckStatus.PASS)
        for name in (
            "fit.model",
            "fit.licence",
            "time.asof",
            "split.clusters_disjoint",
            "split.label_canary",
            "inputs.present",
            "ledger.recorded",
        )
    )
    exp = Exposure(declared_before_look=True, clusters_seen_before=())
    return build_claim(contract, checks, comp, exp, run_id=preds.run_id)


def _write_indep_chain(
    path: Path,
    contract: Contract,
    preds: PredictionSet,
    truth: TruthSet,
    claim: Claim,
) -> tuple[list[str], list[dict[str, Any]]]:
    c_dump = contract.model_dump(mode="json")
    c_digest = _indep_sha256(_indep_json(c_dump))
    l0, h0, d0 = _indep_line(
        0, "2026-07-01T12:00:00.000000Z", "declare", c_digest, {"contract": c_dump}, GENESIS
    )
    l1, h1, d1 = _indep_line(
        1,
        "2026-07-01T12:01:00.000000Z",
        "prior",
        None,
        {"namespace": "fire", "clusters": ["fire:old1"], "where": "archive"},
        h0,
    )
    l2, h2, d2 = _indep_line(
        2,
        "2026-07-01T12:02:00.000000Z",
        "look",
        c_digest,
        {
            "run_id": preds.run_id,
            "clusters": sorted(set(_CLUSTERS)),
            "predictions_digest": preds.digest(),
            "truth_digest": truth.digest(),
        },
        h1,
    )
    l3, _, d3 = _indep_line(
        3,
        "2026-07-01T12:03:00.000000Z",
        "result",
        c_digest,
        {
            "run_id": claim.run_id,
            "verdict": claim.verdict.value,
            "claim_digest": _indep_sha256(_indep_json(claim.model_dump(mode="json"))),
        },
        h2,
    )
    lines = [l0, l1, l2, l3]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines, [d0, d1, d2, d3]


def _rehash_doc(doc: dict[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "hash"}
    return _indep_json({**body, "hash": _indep_sha256(_indep_json(body))})


def test_first_and_later_lines_match_independent_json_and_hash(tmp_path: Path) -> None:
    """R7: first and later ledger lines match text and hashes built independently."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    claim = _make_claim(contract, preds, truth)

    t0 = datetime(2026, 7, 1, 12, 0, 0, 123456, tzinfo=UTC)
    t1 = datetime(2026, 7, 1, 12, 5, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 7, 1, 12, 6, 0, 654321, tzinfo=UTC)
    t3 = datetime(2026, 7, 1, 11, 59, 0, 0, tzinfo=UTC)  # non-monotonic clock is allowed

    e0 = declare(ws, contract, at=t0)
    e1 = record_look(ws, contract, preds, truth, at=t1)
    e2 = record_result(ws, claim, at=t2)
    e3 = record_prior(ws, "fire", ["fire:z", "fire:a", "fire:z"], "notebook-1", at=t3)

    c_dump = contract.model_dump(mode="json")
    c_digest = _indep_sha256(_indep_json(c_dump))
    want_l0, want_h0, _ = _indep_line(
        0, "2026-07-01T12:00:00.123456Z", "declare", c_digest, {"contract": c_dump}, GENESIS
    )
    want_l1, want_h1, _ = _indep_line(
        1,
        "2026-07-01T12:05:00.000000Z",
        "look",
        c_digest,
        {
            "run_id": preds.run_id,
            "clusters": sorted(set(_CLUSTERS)),
            "predictions_digest": preds.digest(),
            "truth_digest": truth.digest(),
        },
        want_h0,
    )
    want_claim_digest = _indep_sha256(_indep_json(claim.model_dump(mode="json")))
    assert claim_digest(claim) == want_claim_digest
    want_l2, want_h2, _ = _indep_line(
        2,
        "2026-07-01T12:06:00.654321Z",
        "result",
        c_digest,
        {"run_id": claim.run_id, "verdict": claim.verdict.value, "claim_digest": want_claim_digest},
        want_h1,
    )
    want_l3, want_h3, _ = _indep_line(
        3,
        "2026-07-01T11:59:00.000000Z",
        "prior",
        None,
        {"namespace": "fire", "clusters": ["fire:a", "fire:z"], "where": "notebook-1"},
        want_h2,
    )

    assert (e0.line(), e0.hash) == (want_l0, want_h0)
    assert (e1.line(), e1.hash) == (want_l1, want_h1)
    assert (e2.line(), e2.hash) == (want_l2, want_h2)
    assert (e3.line(), e3.hash) == (want_l3, want_h3)

    raw_bytes = ws.ledger_path.read_bytes()
    assert raw_bytes == ("\n".join([want_l0, want_l1, want_l2, want_l3]) + "\n").encode("utf-8")
    entries = read_ledger(ws.ledger_path)
    assert entries == (e0, e1, e2, e3)
    assert Entry.model_validate_json(want_l0) == e0
    assert KINDS == ("declare", "look", "result", "prior")


def test_read_ledger_missing_file_returns_empty_and_refuses_bad_paths(tmp_path: Path) -> None:
    """R7: read_ledger returns empty tuple for missing file and refuses directories or non-Paths."""
    missing = tmp_path / "ledger.jsonl"
    assert read_ledger(missing) == ()
    assert not missing.exists()

    with pytest.raises(LedgerError):
        read_ledger(tmp_path)
    for bad in (str(missing), None, 123):
        with pytest.raises(ValueError):
            read_ledger(bad)  # type: ignore[arg-type]


def _make_structural_corruptions(lines: list[str]) -> dict[str, bytes]:
    return {
        "removed_middle": ("\n".join([lines[0], lines[2], lines[3]]) + "\n").encode("utf-8"),
        "removed_first": ("\n".join(lines[1:]) + "\n").encode("utf-8"),
        "swapped_lines": ("\n".join([lines[0], lines[2], lines[1], lines[3]]) + "\n").encode(
            "utf-8"
        ),
        "duplicated_line": (
            "\n".join([lines[0], lines[1], lines[1], lines[2], lines[3]]) + "\n"
        ).encode("utf-8"),
        "missing_last_newline": ("\n".join(lines)).encode("utf-8"),
        "empty_middle_line": (
            "\n".join([lines[0], "", lines[1], lines[2], lines[3]]) + "\n"
        ).encode("utf-8"),
        "empty_trailing_line": ("\n".join(lines) + "\n\n").encode("utf-8"),
        "only_newline": b"\n",
        "extra_spaces": (
            lines[0].replace(":", ": ", 1) + "\n" + "\n".join(lines[1:]) + "\n"
        ).encode("utf-8"),
        "trailing_space": (lines[0] + " \n" + "\n".join(lines[1:]) + "\n").encode("utf-8"),
        "crlf_ending": ("\r\n".join(lines) + "\r\n").encode("utf-8"),
        "duplicate_top_key": (lines[0][:-1] + ',"seq":0}\n' + "\n".join(lines[1:]) + "\n").encode(
            "utf-8"
        ),
        "duplicate_nested_key": (
            lines[1].replace('"where":"archive"', '"where":"archive","where":"archive"') + "\n"
        ).encode("utf-8"),
        "non_utf8_bytes": b"\xff\xfe\x00\n",
        "nan_constant": (lines[0].replace('"seq":0', '"seq":NaN') + "\n").encode("utf-8"),
    }


@pytest.mark.parametrize(
    "case_name",
    [
        "removed_middle",
        "removed_first",
        "swapped_lines",
        "duplicated_line",
        "missing_last_newline",
        "empty_middle_line",
        "empty_trailing_line",
        "only_newline",
        "extra_spaces",
        "trailing_space",
        "crlf_ending",
        "duplicate_top_key",
        "duplicate_nested_key",
        "non_utf8_bytes",
        "nan_constant",
    ],
)
def test_structural_corruptions_refused_by_reader_and_writers(
    tmp_path: Path, case_name: str
) -> None:
    """R7: read_ledger and all writers refuse structurally corrupt files without altering bytes."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    claim = _make_claim(contract, preds, truth)
    lines, _ = _write_indep_chain(ws.ledger_path, contract, preds, truth, claim)

    corrupt_bytes = _make_structural_corruptions(lines)[case_name]
    ws.ledger_path.write_bytes(corrupt_bytes)

    with pytest.raises(LedgerError):
        read_ledger(ws.ledger_path)

    for writer_call in (
        lambda: declare(ws, _make_contract(contract_id="c-new"), at=_T0),
        lambda: record_look(ws, contract, preds, truth, at=_T0),
        lambda: record_result(ws, claim, at=_T0),
        lambda: record_prior(ws, "fire", ["fire:x"], "src", at=_T0),
    ):
        with pytest.raises(LedgerError):
            writer_call()
        assert ws.ledger_path.read_bytes() == corrupt_bytes


def _make_field_corruptions(
    lines: list[str], docs: list[dict[str, Any]], contract: Contract
) -> dict[str, bytes]:
    def _join(items: list[str]) -> bytes:
        return ("\n".join(items) + "\n").encode("utf-8")

    # Mutated fields as-is and with hash recomputed
    ts_bad_asis = {**docs[0], "ts": "2026-07-02T12:00:00.000000Z"}
    ts_rehashed_breaks_chain = _rehash_doc({**docs[0], "ts": "2026-07-02T12:00:00.000000Z"})
    ts_invalid_rehashed = _rehash_doc({**docs[3], "ts": "2026-07-01T12:03:00Z"})
    ts_bad_date_rehashed = _rehash_doc({**docs[3], "ts": "2026-02-30T12:03:00.000000Z"})

    seq_asis = {**docs[1], "seq": 9}
    seq_rehashed = _rehash_doc({**docs[1], "seq": 9})

    prev_asis = {**docs[1], "prev": "a" * 64}
    prev_rehashed = _rehash_doc({**docs[1], "prev": "a" * 64})

    kind_asis = {**docs[1], "kind": "look"}
    kind_rehashed = _rehash_doc({**docs[1], "kind": "look"})
    kind_unknown_rehashed = _rehash_doc({**docs[1], "kind": "bogus"})

    extra_payload = _rehash_doc({**docs[3], "payload": {**docs[3]["payload"], "extra": 1}})
    missing_payload = _rehash_doc({**docs[3], "payload": {"run_id": docs[3]["payload"]["run_id"]}})

    other_c = _make_contract(contract_id="c-wrong")
    wrong_declare_digest = _rehash_doc(
        {**docs[0], "payload": {"contract": other_c.model_dump(mode="json")}}
    )
    second_declare_line, _, _ = _indep_line(
        4,
        "2026-07-01T12:04:00.000000Z",
        "declare",
        docs[0]["contract_digest"],
        {"contract": contract.model_dump(mode="json")},
        docs[3]["hash"],
    )
    look_before_declare_line, _, _ = _indep_line(
        0,
        "2026-07-01T12:00:00.000000Z",
        "look",
        docs[2]["contract_digest"],
        docs[2]["payload"],
        GENESIS,
    )
    result_before_look_line, _, _ = _indep_line(
        1,
        "2026-07-01T12:01:00.000000Z",
        "result",
        docs[3]["contract_digest"],
        docs[3]["payload"],
        docs[0]["hash"],
    )
    unsorted_prior = _rehash_doc(
        {
            **docs[1],
            "payload": {"namespace": "fire", "clusters": ["fire:b", "fire:a"], "where": "x"},
        }
    )
    dup_prior = _rehash_doc(
        {
            **docs[1],
            "payload": {"namespace": "fire", "clusters": ["fire:a", "fire:a"], "where": "x"},
        }
    )
    empty_prior = _rehash_doc(
        {**docs[1], "payload": {"namespace": "fire", "clusters": [], "where": "x"}}
    )
    prior_with_digest = _rehash_doc({**docs[1], "contract_digest": "a" * 64})
    bad_verdict = _rehash_doc({**docs[3], "payload": {**docs[3]["payload"], "verdict": "MAYBE"}})
    bad_truth_digest = _rehash_doc(
        {**docs[2], "payload": {**docs[2]["payload"], "truth_digest": "not-hex"}}
    )
    bad_pred_digest = _rehash_doc(
        {**docs[2], "payload": {**docs[2]["payload"], "predictions_digest": "not-hex"}}
    )
    bad_claim_digest = _rehash_doc(
        {**docs[3], "payload": {**docs[3]["payload"], "claim_digest": "not-hex"}}
    )
    result_wrong_run = _rehash_doc(
        {**docs[3], "payload": {**docs[3]["payload"], "run_id": "other-run"}}
    )
    no_status_c = {k: v for k, v in contract.model_dump(mode="json").items() if k != "status"}
    declare_missing_default = _rehash_doc({**docs[0], "payload": {"contract": no_status_c}})

    return {
        "ts_as_is": _join([_indep_json(ts_bad_asis), lines[1], lines[2], lines[3]]),
        "ts_rehashed_chain": _join([ts_rehashed_breaks_chain, lines[1], lines[2], lines[3]]),
        "ts_invalid_rehashed": _join([lines[0], lines[1], lines[2], ts_invalid_rehashed]),
        "ts_bad_date_rehashed": _join([lines[0], lines[1], lines[2], ts_bad_date_rehashed]),
        "seq_as_is": _join([lines[0], _indep_json(seq_asis), lines[2], lines[3]]),
        "seq_rehashed": _join([lines[0], seq_rehashed, lines[2], lines[3]]),
        "prev_as_is": _join([lines[0], _indep_json(prev_asis), lines[2], lines[3]]),
        "prev_rehashed": _join([lines[0], prev_rehashed, lines[2], lines[3]]),
        "kind_as_is": _join([lines[0], _indep_json(kind_asis), lines[2], lines[3]]),
        "kind_rehashed": _join([lines[0], kind_rehashed, lines[2], lines[3]]),
        "kind_unknown_rehashed": _join([lines[0], kind_unknown_rehashed, lines[2], lines[3]]),
        "payload_extra_key": _join([lines[0], lines[1], lines[2], extra_payload]),
        "payload_missing_key": _join([lines[0], lines[1], lines[2], missing_payload]),
        "declare_wrong_digest": _join([wrong_declare_digest]),
        "declare_missing_default": _join([declare_missing_default]),
        "second_declare": _join([*lines, second_declare_line]),
        "look_before_declare": _join([look_before_declare_line]),
        "result_before_look": _join([lines[0], result_before_look_line]),
        "result_wrong_run": _join([lines[0], lines[1], lines[2], result_wrong_run]),
        "unsorted_prior_clusters": _join([lines[0], unsorted_prior]),
        "dup_prior_clusters": _join([lines[0], dup_prior]),
        "empty_prior_clusters": _join([lines[0], empty_prior]),
        "prior_with_digest": _join([lines[0], prior_with_digest]),
        "unknown_verdict": _join([lines[0], lines[1], lines[2], bad_verdict]),
        "bad_truth_digest": _join([lines[0], lines[1], bad_truth_digest]),
        "bad_pred_digest": _join([lines[0], lines[1], bad_pred_digest]),
        "bad_claim_digest": _join([lines[0], lines[1], lines[2], bad_claim_digest]),
    }


@pytest.mark.parametrize(
    "case_name",
    [
        "ts_as_is",
        "ts_rehashed_chain",
        "ts_invalid_rehashed",
        "ts_bad_date_rehashed",
        "seq_as_is",
        "seq_rehashed",
        "prev_as_is",
        "prev_rehashed",
        "kind_as_is",
        "kind_rehashed",
        "kind_unknown_rehashed",
        "payload_extra_key",
        "payload_missing_key",
        "declare_wrong_digest",
        "declare_missing_default",
        "second_declare",
        "look_before_declare",
        "result_before_look",
        "result_wrong_run",
        "unsorted_prior_clusters",
        "dup_prior_clusters",
        "empty_prior_clusters",
        "prior_with_digest",
        "unknown_verdict",
        "bad_truth_digest",
        "bad_pred_digest",
        "bad_claim_digest",
    ],
)
def test_field_and_rule_corruptions_refused_by_reader_and_writers(
    tmp_path: Path, case_name: str
) -> None:
    """R7: read_ledger and writers refuse tampered fields, bad payloads, and broken order rules."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    claim = _make_claim(contract, preds, truth)
    lines, docs = _write_indep_chain(ws.ledger_path, contract, preds, truth, claim)

    corrupt_bytes = _make_field_corruptions(lines, docs, contract)[case_name]
    ws.ledger_path.write_bytes(corrupt_bytes)

    with pytest.raises(LedgerError):
        read_ledger(ws.ledger_path)

    for writer_call in (
        lambda: declare(ws, _make_contract(contract_id="c-new"), at=_T0),
        lambda: record_look(ws, contract, preds, truth, at=_T0),
        lambda: record_result(ws, claim, at=_T0),
        lambda: record_prior(ws, "fire", ["fire:x"], "src", at=_T0),
    ):
        with pytest.raises(LedgerError):
            writer_call()
        assert ws.ledger_path.read_bytes() == corrupt_bytes


def test_declare_idempotent_record_look_twice_and_truthless_look(tmp_path: Path) -> None:
    """R7: declare is idempotent, record_look appends on every call, and truth=None is supported."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()

    first = declare(ws, contract, at=_T0)
    second = declare(ws, contract, at=_T0 + timedelta(minutes=5))
    assert second == first
    assert len(read_ledger(ws.ledger_path)) == 1

    look1 = record_look(ws, contract, preds, truth, at=_T0 + timedelta(minutes=1))
    look2 = record_look(ws, contract, preds, truth, at=_T0 + timedelta(minutes=2))
    look3 = record_look(ws, contract, preds, None, at=_T0 + timedelta(minutes=3))
    assert look1.seq == 1 and look2.seq == 2 and look3.seq == 3
    assert look2.prev == look1.hash
    assert look3.payload["truth_digest"] is None
    assert len(read_ledger(ws.ledger_path)) == 4


def test_missing_prerequisites_refused_without_creating_or_altering_ledger(tmp_path: Path) -> None:
    """R7: record_look without declare and record_result without look refuse and leave no trace."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    claim = _make_claim(contract, preds, truth)

    # Fresh workspace: neither call creates ledger.jsonl
    with pytest.raises(LedgerError):
        record_look(ws, contract, preds, truth, at=_T0)
    assert not ws.ledger_path.exists()

    with pytest.raises(LedgerError):
        record_result(ws, claim, at=_T0)
    assert not ws.ledger_path.exists()

    # Existing ledger with only a declare: refused calls leave bytes intact
    declare(ws, contract, at=_T0)
    before = ws.ledger_path.read_bytes()

    with pytest.raises(LedgerError):
        record_look(ws, _make_contract(contract_id="other"), preds, truth, at=_T0)
    assert ws.ledger_path.read_bytes() == before

    with pytest.raises(LedgerError):
        record_result(ws, claim, at=_T0)
    assert ws.ledger_path.read_bytes() == before


def test_timezones_and_wrong_argument_types_in_writers_and_readers(tmp_path: Path) -> None:
    """R7: naive times and bad types are refused untouched, and other zones convert to UTC."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    claim = _make_claim(contract, preds, truth)

    # Naive datetime refused before creating file
    naive = datetime(2026, 7, 1, 12, 0, 0)
    for call in (
        lambda: declare(ws, contract, at=naive),
        lambda: record_look(ws, contract, preds, truth, at=naive),
        lambda: record_result(ws, claim, at=naive),
        lambda: record_prior(ws, "fire", ["fire:c1"], "src", at=naive),
    ):
        with pytest.raises(ValueError):
            call()
    assert not ws.ledger_path.exists()

    # Non-UTC timezone stored in UTC
    tz_minus7 = timezone(timedelta(hours=-7))
    tz_plus530 = timezone(timedelta(hours=5, minutes=30))
    e0 = declare(ws, contract, at=datetime(2026, 7, 1, 5, 30, 0, 500000, tzinfo=tz_minus7))
    assert e0.ts == "2026-07-01T12:30:00.500000Z"
    e1 = record_prior(
        ws,
        "fire",
        ("fire:b", "fire:a", "fire:b"),
        "paper",
        at=datetime(2026, 7, 1, 18, 0, 0, tzinfo=tz_plus530),
    )
    assert e1.ts == "2026-07-01T12:30:00.000000Z"
    assert e1.payload["clusters"] == ["fire:a", "fire:b"]

    before = ws.ledger_path.read_bytes()
    bad_calls: tuple[Any, ...] = (
        lambda: declare("ws", contract, at=_T0),  # type: ignore[arg-type]
        lambda: declare(ws, "contract", at=_T0),  # type: ignore[arg-type]
        lambda: declare(ws, contract, at="2026-07-01T12:00:00Z"),  # type: ignore[arg-type]
        lambda: record_look("ws", contract, preds, truth, at=_T0),  # type: ignore[arg-type]
        lambda: record_look(ws, "c", preds, truth, at=_T0),  # type: ignore[arg-type]
        lambda: record_look(ws, contract, "p", truth, at=_T0),  # type: ignore[arg-type]
        lambda: record_look(ws, contract, preds, "t", at=_T0),  # type: ignore[arg-type]
        lambda: record_result("ws", claim, at=_T0),  # type: ignore[arg-type]
        lambda: record_result(ws, "claim", at=_T0),  # type: ignore[arg-type]
        lambda: record_prior("ws", "fire", ["a"], "w", at=_T0),  # type: ignore[arg-type]
        lambda: record_prior(ws, "BAD-NS", ["a"], "w", at=_T0),
        lambda: record_prior(ws, 123, ["a"], "w", at=_T0),  # type: ignore[arg-type]
        lambda: record_prior(ws, "fire", "fire:c1", "w", at=_T0),
        lambda: record_prior(ws, "fire", {"fire:c1"}, "w", at=_T0),  # type: ignore[arg-type]
        lambda: record_prior(ws, "fire", [], "w", at=_T0),
        lambda: record_prior(ws, "fire", ["fire:c1", "   "], "w", at=_T0),
        lambda: record_prior(ws, "fire", ["fire:c1", 7], "w", at=_T0),  # type: ignore[list-item]
        lambda: record_prior(ws, "fire", ["fire:c1"], "   ", at=_T0),
        lambda: claim_digest("not-a-claim"),  # type: ignore[arg-type]
    )
    for bad_call in bad_calls:
        with pytest.raises(ValueError):
            bad_call()
    assert ws.ledger_path.read_bytes() == before


def test_symlink_ledger_is_refused_and_target_untouched(tmp_path: Path) -> None:
    """R7: writers refuse a ledger path that is a symbolic link and leave its target untouched."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    claim = _make_claim(contract, preds, truth)

    # Case 1: symlink pointing to an existing file
    target = tmp_path / "real_ledger.jsonl"
    target.write_bytes(b"untouched-bytes\n")
    ws.ledger_path.symlink_to(target)

    for writer_call in (
        lambda: declare(ws, contract, at=_T0),
        lambda: record_look(ws, contract, preds, truth, at=_T0),
        lambda: record_result(ws, claim, at=_T0),
        lambda: record_prior(ws, "fire", ["fire:c1"], "paper", at=_T0),
    ):
        with pytest.raises(LedgerError):
            writer_call()
    assert target.read_bytes() == b"untouched-bytes\n"

    # Case 2: broken symlink (target does not exist)
    ws.ledger_path.unlink()
    missing_target = tmp_path / "should_not_be_created.jsonl"
    ws.ledger_path.symlink_to(missing_target)
    with pytest.raises(LedgerError):
        declare(ws, contract, at=_T0)
    with pytest.raises(LedgerError):
        record_prior(ws, "fire", ["fire:c1"], "paper", at=_T0)
    assert not missing_target.exists()


def test_eight_processes_append_320_lines_without_loss_or_extra_files(tmp_path: Path) -> None:
    """R7: eight concurrent processes adding 40 lines each leave 320 lines and no lock file."""
    ws = open_workspace(tmp_path)
    worker_code = (
        "import sys\n"
        "from datetime import UTC, datetime\n"
        "from pathlib import Path\n"
        "from honua_fire.ledger import record_prior\n"
        "from honua_fire.workspace import open_workspace\n"
        "ws = open_workspace(Path(sys.argv[1]))\n"
        "wid = int(sys.argv[2])\n"
        "for i in range(40):\n"
        "    at = datetime(2026, 7, 1, 12, wid, i, tzinfo=UTC)\n"
        "    record_prior(ws, 'fire', [f'fire:w{wid}_{i}'], f'worker-{wid}-{i}', at=at)\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(ws.root), str(wid)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for wid in range(8)
    ]
    for proc in procs:
        _, stderr = proc.communicate(timeout=60)
        assert proc.returncode == 0, f"worker failed: {stderr}"

    entries = read_ledger(ws.ledger_path)
    assert len(entries) == 320
    assert [e.seq for e in entries] == list(range(320))
    wheres = {e.payload["where"] for e in entries}
    assert wheres == {f"worker-{w}-{i}" for w in range(8) for i in range(40)}
    assert list(ws.root.iterdir()) == [ws.ledger_path]


def test_contains_head_covers_genesis_entries_truncation_and_bad_heads(tmp_path: Path) -> None:
    """R7: contains_head checks GENESIS, each hash, truncated ledgers, and refuses bad heads."""
    ws = open_workspace(tmp_path)
    assert contains_head((), GENESIS) is True
    assert contains_head((), "a" * 64) is False

    for i in range(6):
        record_prior(ws, "fire", [f"fire:c{i}"], f"src-{i}", at=_T0 + timedelta(minutes=i))
    entries = read_ledger(ws.ledger_path)
    assert contains_head(entries, GENESIS) is True
    for entry in entries:
        assert contains_head(entries, entry.hash) is True

    # Cut ledger in half: still reads, no longer contains old head
    raw_lines = ws.ledger_path.read_text(encoding="utf-8").splitlines()
    ws.ledger_path.write_text("\n".join(raw_lines[:3]) + "\n", encoding="utf-8")
    half = read_ledger(ws.ledger_path)
    assert len(half) == 3
    assert contains_head(half, entries[2].hash) is True
    assert contains_head(half, entries[5].hash) is False

    for bad_head in ("not-hex", "0" * 63, "0" * 65, "A" * 64, 123, None):
        with pytest.raises(ValueError):
            contains_head(half, bad_head)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        contains_head("not-a-sequence", GENESIS)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        contains_head(["not-an-entry"], GENESIS)  # type: ignore[list-item]


def test_check_recorded_passes_on_match_and_fails_on_any_difference(tmp_path: Path) -> None:
    """R7: check_recorded returns PASS only when contract, run_id, predictions, and truth match."""
    ws = open_workspace(tmp_path)
    c1 = _make_contract(contract_id="c-1")
    c2 = _make_contract(contract_id="c-2")
    p1 = _make_preds(run_id="run-1", offset=0.0)
    p_other_run = _make_preds(run_id="run-2", offset=0.0)
    p_other_vals = _make_preds(run_id="run-1", offset=0.5)
    t1 = _make_truth(shift=0.0)
    t2 = _make_truth(shift=0.5)

    declare(ws, c1, at=_T0)
    declare(ws, c2, at=_T0)
    record_look(ws, c1, p1, t1, at=_T0)
    record_look(ws, c1, p_other_run, None, at=_T0)
    entries = read_ledger(ws.ledger_path)

    res_ok = check_recorded(entries, c1, p1, t1)
    assert res_ok.check == "ledger.recorded"
    assert res_ok.status == CheckStatus.PASS
    assert res_ok.stamp is None

    res_no_truth_ok = check_recorded(entries, c1, p_other_run, None)
    assert res_no_truth_ok.status == CheckStatus.PASS and res_no_truth_ok.stamp is None

    for args in (
        (entries, c2, p1, t1),  # contract differs
        (entries, c1, p_other_run, t1),  # run_id / truth differs
        (entries, c1, p_other_vals, t1),  # predictions differ
        (entries, c1, p1, t2),  # truth differs
        (entries, c1, p1, None),  # truth None vs recorded digest
        ((), c1, p1, t1),  # empty ledger
    ):
        res = check_recorded(*args)
        assert res.check == "ledger.recorded"
        assert res.status == CheckStatus.FAIL
        assert res.reason.strip()
        assert res.stamp is None


def test_exposure_prior_namespace_other_contract_truthless_equal_and_second_try(
    tmp_path: Path,
) -> None:
    """R7: exposure computes clusters_seen_before for every prior and look rule in the standard."""
    c_main = _make_contract(contract_id="c-main", cluster_ns="fire")
    c_same_ns = _make_contract(contract_id="c-same-ns", cluster_ns="fire", question="Other Q?")
    other_ns_clusters = tuple(f"wx:c{i}" for i in range(1, 7))
    c_other_ns = _make_contract(
        contract_id="c-other-ns", cluster_ns="wx", clusters=other_ns_clusters
    )

    p_main = _make_preds(run_id="run-main", offset=0.0)
    p_try2 = _make_preds(run_id="run-try2", offset=0.25)
    p_other_ns = _make_preds(run_id="run-wx", clusters=other_ns_clusters)
    t_main = _make_truth()
    t_other_ns = _make_truth(clusters=other_ns_clusters)

    # 1. Prior line (same namespace)
    ws1 = open_workspace(tmp_path / "case1") if (tmp_path / "case1").mkdir() is None else None
    assert ws1 is not None
    record_prior(ws1, "fire", ["fire:c4", "fire:c2", "fire:unrelated"], "old-study", at=_T0)
    declare(ws1, c_main, at=_T0)
    record_look(ws1, c_main, p_main, t_main, at=_T0)
    exp1 = exposure(read_ledger(ws1.ledger_path), c_main, p_main, t_main)
    assert exp1 == Exposure(declared_before_look=True, clusters_seen_before=("fire:c2", "fire:c4"))

    # 2. Prior line of another namespace (even with matching cluster text)
    (tmp_path / "case2").mkdir()
    ws2 = open_workspace(tmp_path / "case2")
    record_prior(ws2, "other_ns", ["fire:c1", "fire:c2"], "other-ns-study", at=_T0)
    declare(ws2, c_main, at=_T0)
    record_look(ws2, c_main, p_main, t_main, at=_T0)
    exp2 = exposure(read_ledger(ws2.ledger_path), c_main, p_main, t_main)
    assert exp2 == Exposure(declared_before_look=True, clusters_seen_before=())

    # 3. Look under another contract with same cluster namespace
    (tmp_path / "case3").mkdir()
    ws3 = open_workspace(tmp_path / "case3")
    declare(ws3, c_same_ns, at=_T0)
    record_look(
        ws3,
        c_same_ns,
        _make_preds(run_id="r-other", clusters=("fire:c1", "fire:c5")),
        _make_truth(clusters=("fire:c1", "fire:c5")),
        at=_T0,
    )
    declare(ws3, c_main, at=_T0)
    record_look(ws3, c_main, p_main, t_main, at=_T0)
    exp3 = exposure(read_ledger(ws3.ledger_path), c_main, p_main, t_main)
    assert exp3 == Exposure(declared_before_look=True, clusters_seen_before=("fire:c1", "fire:c5"))

    # 4. Look under a contract with another cluster namespace (overlapping cluster text)
    p4 = tmp_path / "case4_ledger.jsonl"
    c_main_d, c_other_d = c_main.digest(), c_other_ns.digest()
    l0, h0, _ = _indep_line(
        0,
        "2026-07-01T12:00:00.000000Z",
        "declare",
        c_other_d,
        {"contract": c_other_ns.model_dump(mode="json")},
        GENESIS,
    )
    l1, h1, _ = _indep_line(
        1,
        "2026-07-01T12:01:00.000000Z",
        "look",
        c_other_d,
        {
            "run_id": p_other_ns.run_id,
            "clusters": ["fire:c1", "fire:c2"],
            "predictions_digest": p_other_ns.digest(),
            "truth_digest": t_other_ns.digest(),
        },
        h0,
    )
    l2, h2, _ = _indep_line(
        2,
        "2026-07-01T12:02:00.000000Z",
        "declare",
        c_main_d,
        {"contract": c_main.model_dump(mode="json")},
        h1,
    )
    l3, _, _ = _indep_line(
        3,
        "2026-07-01T12:03:00.000000Z",
        "look",
        c_main_d,
        {
            "run_id": p_main.run_id,
            "clusters": sorted(set(_CLUSTERS)),
            "predictions_digest": p_main.digest(),
            "truth_digest": t_main.digest(),
        },
        h2,
    )
    p4.write_text("\n".join([l0, l1, l2, l3]) + "\n", encoding="utf-8")
    assert exposure(read_ledger(p4), c_main, p_main, t_main).clusters_seen_before == ()

    # 5. Look without truth counts for nothing
    (tmp_path / "case5").mkdir()
    ws5 = open_workspace(tmp_path / "case5")
    declare(ws5, c_main, at=_T0)
    record_look(ws5, c_main, p_try2, None, at=_T0)
    record_look(ws5, c_main, p_main, t_main, at=_T0)
    assert exposure(read_ledger(ws5.ledger_path), c_main, p_main, t_main).clusters_seen_before == ()

    # 6. Equal look (same contract, predictions, truth digests even with different run_id)
    p6 = tmp_path / "case6_ledger.jsonl"
    l0, h0, _ = _indep_line(
        0,
        "2026-07-01T12:00:00.000000Z",
        "declare",
        c_main_d,
        {"contract": c_main.model_dump(mode="json")},
        GENESIS,
    )
    l1, h1, _ = _indep_line(
        1,
        "2026-07-01T12:01:00.000000Z",
        "look",
        c_main_d,
        {
            "run_id": "different-run-id",
            "clusters": sorted(set(_CLUSTERS)),
            "predictions_digest": p_main.digest(),
            "truth_digest": t_main.digest(),
        },
        h0,
    )
    l2, _, _ = _indep_line(
        2,
        "2026-07-01T12:02:00.000000Z",
        "look",
        c_main_d,
        {
            "run_id": p_main.run_id,
            "clusters": sorted(set(_CLUSTERS)),
            "predictions_digest": p_main.digest(),
            "truth_digest": t_main.digest(),
        },
        h1,
    )
    p6.write_text("\n".join([l0, l1, l2]) + "\n", encoding="utf-8")
    assert exposure(read_ledger(p6), c_main, p_main, t_main).clusters_seen_before == ()

    # 7. Second try with other predictions under same contract
    (tmp_path / "case7").mkdir()
    ws7 = open_workspace(tmp_path / "case7")
    declare(ws7, c_main, at=_T0)
    record_look(ws7, c_main, p_main, t_main, at=_T0)
    record_look(ws7, c_main, p_try2, t_main, at=_T0)
    exp7 = exposure(read_ledger(ws7.ledger_path), c_main, p_try2, t_main)
    assert exp7 == Exposure(
        declared_before_look=True, clusters_seen_before=tuple(sorted(_CLUSTERS))
    )


def test_exposure_supersedes_paths_and_no_matching_look(tmp_path: Path) -> None:
    """R7: exposure follows supersedes chains for declared_before_look and refuses missing looks."""
    c0 = _make_contract(contract_id="c-0")
    c1 = _make_contract(contract_id="c-1", supersedes=c0.digest())
    c2 = _make_contract(contract_id="c-2", supersedes=c1.digest())
    p0 = _make_preds(run_id="run-0", offset=0.0)
    p1 = _make_preds(run_id="run-1", offset=0.1)
    p2 = _make_preds(run_id="run-2", offset=0.2)
    t = _make_truth()

    # Supersedes contract with a look (with truth) before new declare -> False (1-hop and 2-hop)
    (tmp_path / "s1").mkdir()
    ws1 = open_workspace(tmp_path / "s1")
    declare(ws1, c0, at=_T0)
    record_look(ws1, c0, p0, t, at=_T0)
    declare(ws1, c1, at=_T0)
    declare(ws1, c2, at=_T0)
    record_look(ws1, c1, p1, t, at=_T0)
    record_look(ws1, c2, p2, t, at=_T0)
    e1 = read_ledger(ws1.ledger_path)
    assert exposure(e1, c0, p0, t).declared_before_look is True
    assert exposure(e1, c1, p1, t).declared_before_look is False
    assert exposure(e1, c2, p2, t).declared_before_look is False

    # Supersedes contract with a look only AFTER new declare -> True
    (tmp_path / "s2").mkdir()
    ws2 = open_workspace(tmp_path / "s2")
    declare(ws2, c0, at=_T0)
    record_look(ws2, c0, p0, None, at=_T0)  # truthless look before declare does not taint
    declare(ws2, c1, at=_T0)
    record_look(ws2, c0, p0, t, at=_T0)  # look with truth only after c1 was declared
    record_look(ws2, c1, p1, t, at=_T0)
    assert exposure(read_ledger(ws2.ledger_path), c1, p1, t).declared_before_look is True

    # Supersedes contract not declared in ledger -> False
    (tmp_path / "s3").mkdir()
    ws3 = open_workspace(tmp_path / "s3")
    declare(ws3, c1, at=_T0)
    record_look(ws3, c1, p1, t, at=_T0)
    assert exposure(read_ledger(ws3.ledger_path), c1, p1, t).declared_before_look is False

    # No matching look -> LedgerError
    with pytest.raises(LedgerError):
        exposure(read_ledger(ws3.ledger_path), c1, p2, t)
    with pytest.raises(LedgerError):
        exposure((), c0, p0, t)


def test_exposure_uses_first_matching_look_and_readers_refuse_bad_types(tmp_path: Path) -> None:
    """R7: exposure ignores entries after the first matching look and readers refuse wrong types."""
    ws = open_workspace(tmp_path)
    c = _make_contract()
    p = _make_preds()
    t = _make_truth()
    declare(ws, c, at=_T0)
    record_look(ws, c, p, t, at=_T0)
    record_prior(ws, "fire", ["fire:c1", "fire:c2"], "later-note", at=_T0)
    record_look(ws, c, p, t, at=_T0)
    entries = read_ledger(ws.ledger_path)
    assert exposure(entries, c, p, t) == Exposure(
        declared_before_look=True, clusters_seen_before=()
    )

    for bad_call in (
        lambda: check_recorded("bad", c, p, t),  # type: ignore[arg-type]
        lambda: check_recorded(entries, "bad", p, t),  # type: ignore[arg-type]
        lambda: check_recorded(entries, c, "bad", t),  # type: ignore[arg-type]
        lambda: check_recorded(entries, c, p, "bad"),  # type: ignore[arg-type]
        lambda: exposure("bad", c, p, t),  # type: ignore[arg-type]
        lambda: exposure(entries, "bad", p, t),  # type: ignore[arg-type]
        lambda: exposure(entries, c, "bad", t),  # type: ignore[arg-type]
        lambda: exposure(entries, c, p, "bad"),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_parse_ledger_on_valid_bytes_empty_bytes_and_non_bytes(tmp_path: Path) -> None:
    """R7: parse_ledger parses valid ledger bytes, returns empty on no bytes, refuses text."""
    ws = open_workspace(tmp_path)
    c = _make_contract()
    p = _make_preds()
    t = _make_truth()
    claim = _make_claim(c, p, t)
    lines, _ = _write_indep_chain(ws.ledger_path, c, p, t, claim)
    raw = ws.ledger_path.read_bytes()

    parsed = parse_ledger(raw)
    assert parsed == read_ledger(ws.ledger_path)
    assert [entry.line() for entry in parsed] == lines
    assert parse_ledger(b"") == ()

    with pytest.raises(LedgerError):
        parse_ledger(raw[:-1])  # missing trailing newline

    for bad_input in (raw.decode("utf-8"), "", bytearray(raw), 123, None):
        with pytest.raises(ValueError):
            parse_ledger(bad_input)  # type: ignore[arg-type]


def test_read_ledger_refuses_unknown_kind_with_hex_digest_rehashed(tmp_path: Path) -> None:
    """R7: read_ledger refuses an unknown kind even with valid hex digest and recomputed hash."""
    bad_line, _, _ = _indep_line(
        0,
        "2026-07-01T12:00:00.000000Z",
        "not_a_kind",
        "a" * 64,
        {"note": "x"},
        GENESIS,
    )
    path = tmp_path / "ledger.jsonl"
    path.write_bytes((bad_line + "\n").encode("utf-8"))
    with pytest.raises(LedgerError):
        read_ledger(path)


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-07-01T12:03:00Z",
        "2026-07-01T12:03:00.1Z",
        "2026-07-01T12:03:00.12345Z",
        "2026-7-1T12:03:00.000000Z",
        "2026-07-01 12:03:00.000000Z",
        "2026-07-01T12:03:00.000000+00:00",
    ],
)
def test_read_ledger_refuses_bad_ts_format_rehashed(tmp_path: Path, bad_ts: str) -> None:
    """R7: read_ledger refuses timestamps of wrong format even when strptime would accept them."""
    bad_line, _, _ = _indep_line(
        0,
        bad_ts,
        "prior",
        None,
        {"namespace": "fire", "clusters": ["fire:c1"], "where": "archive"},
        GENESIS,
    )
    path = tmp_path / "ledger.jsonl"
    path.write_bytes((bad_line + "\n").encode("utf-8"))
    with pytest.raises(LedgerError):
        read_ledger(path)


@pytest.mark.parametrize(
    "bad_clusters",
    [
        [""],
        ["   "],
        ["fire:a", "   "],
        [123],
        ["fire:a", 123],
        [None],
    ],
)
def test_read_ledger_refuses_blank_or_non_text_clusters_in_prior_and_look(
    tmp_path: Path, bad_clusters: list[Any]
) -> None:
    """R7: read_ledger refuses blank or non-text cluster ids in both prior and look lines."""
    prior_line, _, _ = _indep_line(
        0,
        "2026-07-01T12:00:00.000000Z",
        "prior",
        None,
        {"namespace": "fire", "clusters": bad_clusters, "where": "archive"},
        GENESIS,
    )
    prior_path = tmp_path / "prior_bad.jsonl"
    prior_path.write_bytes((prior_line + "\n").encode("utf-8"))
    with pytest.raises(LedgerError):
        read_ledger(prior_path)

    c = _make_contract()
    c_dump = c.model_dump(mode="json")
    c_digest = _indep_sha256(_indep_json(c_dump))
    decl_line, h0, _ = _indep_line(
        0, "2026-07-01T12:00:00.000000Z", "declare", c_digest, {"contract": c_dump}, GENESIS
    )
    look_line, _, _ = _indep_line(
        1,
        "2026-07-01T12:01:00.000000Z",
        "look",
        c_digest,
        {
            "run_id": "run-1",
            "clusters": bad_clusters,
            "predictions_digest": "b" * 64,
            "truth_digest": None,
        },
        h0,
    )
    look_path = tmp_path / "look_bad.jsonl"
    look_path.write_bytes(("\n".join([decl_line, look_line]) + "\n").encode("utf-8"))
    with pytest.raises(LedgerError):
        read_ledger(look_path)


@pytest.mark.parametrize("bad_ns", ["", "   ", "FIRE", "1fire", "fire-1", "fire.a", 123, None])
def test_read_ledger_refuses_prior_line_with_invalid_namespace(tmp_path: Path, bad_ns: Any) -> None:
    """R7: read_ledger refuses prior lines whose namespace does not match the identifier pattern."""
    bad_line, _, _ = _indep_line(
        0,
        "2026-07-01T12:00:00.000000Z",
        "prior",
        None,
        {"namespace": bad_ns, "clusters": ["fire:c1"], "where": "archive"},
        GENESIS,
    )
    path = tmp_path / "ledger.jsonl"
    path.write_bytes((bad_line + "\n").encode("utf-8"))
    with pytest.raises(LedgerError):
        read_ledger(path)


def test_ledger_path_that_is_a_folder_is_refused_by_reader_and_writers(tmp_path: Path) -> None:
    """R7: a ledger path that is a directory is refused by read_ledger and all four writers."""
    ws = open_workspace(tmp_path)
    ws.ledger_path.mkdir()
    c = _make_contract()
    p = _make_preds()
    t = _make_truth()
    claim = _make_claim(c, p, t)

    with pytest.raises(LedgerError):
        read_ledger(ws.ledger_path)
    for writer_call in (
        lambda: declare(ws, c, at=_T0),
        lambda: record_look(ws, c, p, t, at=_T0),
        lambda: record_result(ws, claim, at=_T0),
        lambda: record_prior(ws, "fire", ["fire:c1"], "paper", at=_T0),
    ):
        with pytest.raises(LedgerError):
            writer_call()
    assert ws.ledger_path.is_dir()


def test_readers_refuse_entries_that_are_not_a_sequence_of_entry(tmp_path: Path) -> None:
    """R7: contains_head, check_recorded, and exposure refuse non-sequences or non-Entry items."""
    ws = open_workspace(tmp_path)
    c = _make_contract()
    p = _make_preds()
    t = _make_truth()
    e0 = declare(ws, c, at=_T0)
    record_look(ws, c, p, t, at=_T0)
    valid_entries = read_ledger(ws.ledger_path)

    bad_entries_cases: tuple[Any, ...] = (
        123,
        None,
        "not-a-sequence",
        b"bytes-not-entries",
        bytearray(b"bytearray-not-entries"),
        {e0.hash},
        iter(valid_entries),
        [e0, "not-an-entry"],
        (e0, object()),
        [e0.model_dump(mode="json")],
    )
    for bad in bad_entries_cases:
        with pytest.raises(ValueError):
            contains_head(bad, GENESIS)
        with pytest.raises(ValueError):
            check_recorded(bad, c, p, t)
        with pytest.raises(ValueError):
            exposure(bad, c, p, t)
