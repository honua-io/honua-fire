"""Tests for evidence bundle creation, verification, and replay (rule R8)."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from prior_helper import example_prior_work

import honua_fire
from honua_fire import steps
from honua_fire.bundle import (
    BUNDLE_SCHEMA,
    MAX_BUNDLE_BYTES,
    MAX_MEMBER_BYTES,
    MEMBERS,
    NOT_SHOWN,
    REPLAY_ABS_TOL,
    REPLAY_REL_TOL,
    BundleError,
    Level,
    Manifest,
    Member,
    build_evidence,
    replay_bundle,
    verify_bundle,
    write_bundle,
)
from honua_fire.claims import CheckResult, CheckStatus, Claim, Stamp, Verdict, build_claim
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
)
from honua_fire.ledger import (
    Entry,
    LedgerError,
    declare,
    evidence_of,
    exposure,
    read_ledger,
    record_look,
    record_result,
)
from honua_fire.policy import default_policy
from honua_fire.predictions import (
    PredictionSet,
    TruthSet,
    make_predictions,
    make_truth,
    write_predictions,
    write_truth,
)
from honua_fire.rocrate import CRATE_NAME, crate_metadata
from honua_fire.run import Fold, InputUse, RunPlan, RunRecord
from honua_fire.stats import Comparison, compare
from honua_fire.workspace import open_workspace

_T0 = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
_CLUSTERS = ("fire:c1", "fire:c2", "fire:c3", "fire:c4", "fire:c5", "fire:c6")
_NON_LEDGER_CHECKS = (
    "fit.model",
    "fit.licence",
    "time.asof",
    "time.per_unit",
    "split.clusters_disjoint",
    "split.label_canary",
    "inputs.present",
    "population.complete",
    "design.error_rate",
)


def _indep_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _indep_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _indep_ledger_line(
    seq: int,
    ts: str,
    kind: str,
    contract_digest: str | None,
    payload: dict[str, Any],
    prev: str,
) -> tuple[str, str]:
    body: dict[str, Any] = {
        "seq": seq,
        "ts": ts,
        "kind": kind,
        "contract_digest": contract_digest,
        "payload": payload,
        "prev": prev,
    }
    h = _indep_sha256(_indep_json(body).encode("utf-8"))
    return _indep_json({**body, "hash": h}), h


def _make_contract(
    *,
    contract_id: str = "c-bundle-1",
    timing: TimingMode = TimingMode.FORECAST,
    question: str = "Does cand reduce RMSE vs base?",
) -> Contract:
    c_digest = _indep_sha256(_indep_json(sorted(set(_CLUSTERS))).encode("utf-8"))
    return Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id=contract_id,
        study_id="study-bundle",
        question=question,
        unit=Entity(namespace="station", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire cluster"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.RMSE, units="degC"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=timing),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=c_digest,
            enrolment_digest="e" * 64,
        ),
        status=Status.CONFIRMATORY,
    )


def _make_preds(
    *,
    run_id: str = "run-b1",
    cand_bias: float = 0.0,
    base_bias: float = 1.0,
    perturb_first: float = 0.0,
) -> PredictionSet:
    uids: list[str] = []
    cids: list[str] = []
    arms: list[str] = []
    valids: list[datetime] = []
    vals: list[float] = []
    for i, cid in enumerate(_CLUSTERS):
        true_v = 10.0 + i * 0.5
        cand_v = (
            true_v
            + cand_bias
            + (perturb_first if i == 0 else 0.0)
            + (0.01 * i if cand_bias == 0.0 and base_bias != 0.0 else 0.0)
        )
        base_v = true_v + base_bias + (0.02 * i if base_bias != 0.0 else 0.0)
        for arm, val in (("cand", cand_v), ("base", base_v)):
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


def _make_truth(*, perturb_first: float = 0.0) -> TruthSet:
    return make_truth(
        {
            "unit_id": [f"station:u{i}" for i in range(len(_CLUSTERS))],
            "cluster_id": list(_CLUSTERS),
            "truth": [
                10.0 + i * 0.5 + (perturb_first if i == 0 else 0.0) for i in range(len(_CLUSTERS))
            ],
        },
        units="degC",
        synthetic=False,
        label_version="lbl-v1",
    )


def _make_run_record(*, run_id: str = "run-b1") -> RunRecord:
    plan = RunPlan(
        model_card=None,
        model_inputs=(),
        input_sources=("era5",),
        variables=(),
        area=None,
        lead_hours=(),
        valid_from=_T0,
        valid_to=_T0 + timedelta(hours=6),
    )
    return RunRecord(
        schema_version="honua.fire.run.v2",
        run_id=run_id,
        plan=plan,
        started_at=_T0,
        finished_at=_T0 + timedelta(minutes=5),
        code_version="0.3.0.dev0",
        code_digest="a" * 64,
        weights_sha256=None,
        weights_licence=None,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=_CLUSTERS, fitted_on=(), labels_until=None),),
        inputs=(
            InputUse(
                source="era5",
                data_from=_T0 - timedelta(hours=6),
                data_to=_T0,
                latest_offset_hours=-1.0,
                digest="b" * 64,
            ),
        ),
        seed=42,
        device="cpu",
        synthetic=False,
        cost=None,
    )


def _pass_checks() -> tuple[CheckResult, ...]:
    return tuple(CheckResult(check=name, status=CheckStatus.PASS) for name in _NON_LEDGER_CHECKS)


@dataclass(frozen=True)
class _BundleFixture:
    contract: Contract
    preds: PredictionSet
    truth: TruthSet | None
    run_record: RunRecord
    checks: tuple[CheckResult, ...]
    entries: tuple[Entry, ...]
    look: Entry
    comparison: Comparison | None
    claim: Claim
    bundle_path: Path


def _build_fixture(
    tmp_path: Path,
    *,
    with_truth: bool = True,
    include_truth: bool = True,
    cand_bias: float = 0.0,
    base_bias: float = 1.0,
    subdir: str = "ws",
    bundle_name: str = "evidence.firebundle",
) -> _BundleFixture:
    ws_dir = tmp_path / subdir
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws = open_workspace(ws_dir)
    contract = _make_contract()
    preds = _make_preds(cand_bias=cand_bias, base_bias=base_bias)
    truth = _make_truth() if with_truth else None
    run_record = _make_run_record(run_id=preds.run_id)
    checks = _pass_checks()

    declare(ws, contract, at=_T0)
    ev = evidence_of(preds, truth, run_record, (), ("apache-2.0", "mit"))
    look = record_look(ws, contract, ev, at=_T0 + timedelta(minutes=1))
    entries_pre = read_ledger(ws.ledger_path)
    comparison, claim = build_evidence(contract, preds, truth, checks, entries_pre, look)
    record_result(ws, claim, look, at=_T0 + timedelta(minutes=2))
    entries = read_ledger(ws.ledger_path)

    b_dir = tmp_path / f"out_{subdir}"
    b_dir.mkdir(parents=True, exist_ok=True)
    b_path = b_dir / bundle_name
    write_bundle(
        b_path,
        contract=contract,
        predictions=preds,
        truth=truth,
        run_record=run_record,
        checks=checks,
        entries=entries,
        look=look,
        include_truth=include_truth,
    )
    return _BundleFixture(
        contract=contract,
        preds=preds,
        truth=truth,
        run_record=run_record,
        checks=checks,
        entries=entries,
        look=look,
        comparison=comparison,
        claim=claim,
        bundle_path=b_path,
    )


def _read_zip_members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path, "r") as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def _write_raw_zip(
    path: Path,
    items: list[tuple[str, bytes]],
    *,
    compression: int = zipfile.ZIP_DEFLATED,
) -> Path:
    with zipfile.ZipFile(path, "w", compression=compression) as zf:
        for name, data in items:
            zinfo = zipfile.ZipInfo(filename=name)
            zinfo.compress_type = compression
            zf.writestr(zinfo, data)
    return path


def _write_rehashed_bundle(
    src_members: dict[str, bytes],
    dest: Path,
    *,
    replacements: dict[str, bytes] | None = None,
    drop: tuple[str, ...] = (),
    manifest_updates: dict[str, Any] | None = None,
) -> Path:
    members = dict(src_members)
    for name in drop:
        members.pop(name, None)
    if replacements:
        members.update(replacements)
    manifest_doc = json.loads(members["manifest.json"].decode("utf-8"))
    if manifest_updates:
        manifest_doc.update(manifest_updates)
    members["manifest.json"] = _indep_json(manifest_doc).encode("utf-8")
    if (replacements is None or CRATE_NAME not in replacements) and CRATE_NAME in members:
        try:
            members[CRATE_NAME] = crate_metadata(
                {name: data for name, data in members.items() if name != CRATE_NAME}
            )
        except ValueError:
            pass
    manifest_doc["members"] = {
        name: {"sha256": _indep_sha256(data), "size": len(data)}
        for name, data in members.items()
        if name != "manifest.json"
    }
    members["manifest.json"] = _indep_json(manifest_doc).encode("utf-8")
    ordered = [(name, members[name]) for name in MEMBERS if name in members]
    return _write_raw_zip(dest, ordered)


def test_build_evidence_matches_hand_built_claim_and_refuses_bad_inputs(tmp_path: Path) -> None:
    """R8: build_evidence equals manual compare and build_claim and refuses invalid inputs."""
    ws = open_workspace(tmp_path / "main") if (tmp_path / "main").mkdir() is None else None
    assert ws is not None
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    rec = _make_run_record(run_id=preds.run_id)
    checks = _pass_checks()
    ev = evidence_of(preds, truth, rec, (), ("mit",))
    ev_nt = evidence_of(preds, None, rec, (), ("mit",))

    # Look from another workspace not in ws's ledger -> LedgerError
    (tmp_path / "foreign").mkdir()
    ws_f = open_workspace(tmp_path / "foreign")
    declare(ws_f, contract, at=_T0)
    foreign_look = record_look(ws_f, contract, ev, at=_T0 + timedelta(seconds=5))

    declare(ws, contract, at=_T0)
    with pytest.raises(LedgerError):
        build_evidence(contract, preds, truth, checks, read_ledger(ws.ledger_path), foreign_look)

    look = record_look(ws, contract, ev, at=_T0 + timedelta(minutes=1))
    entries = read_ledger(ws.ledger_path)

    comp, claim = build_evidence(contract, preds, truth, checks, entries, look)
    hand_comp = compare(contract, preds, truth)
    hand_exp = exposure(entries, contract, look)
    recorded = CheckResult(check="ledger.recorded", status=CheckStatus.PASS)
    hand_claim = build_claim(
        contract,
        [*checks, recorded],
        hand_comp,
        hand_exp,
        run_id=preds.run_id,
        truth_available=True,
    )
    assert comp == hand_comp
    assert claim == hand_claim

    # Run with no truth (forecast)
    look_nt = record_look(ws, contract, ev_nt, at=_T0 + timedelta(minutes=2))
    entries_nt = read_ledger(ws.ledger_path)
    comp_nt, claim_nt = build_evidence(contract, preds, None, checks, entries_nt, look_nt)
    hand_exp_nt = exposure(entries_nt, contract, look_nt)
    hand_claim_nt = build_claim(
        contract, [*checks, recorded], None, hand_exp_nt, run_id=preds.run_id, truth_available=False
    )
    assert comp_nt is None
    assert claim_nt == hand_claim_nt
    assert claim_nt.verdict == Verdict.FORECAST_NO_TRUTH

    # Refusals: ledger.recorded passed in checks, bad checks container, bad argument types
    with pytest.raises(ValueError):
        build_evidence(contract, preds, truth, [*checks, recorded], entries, look)
    for bad_checks in (set(checks), iter(checks), "fit.model", [*checks, "not-a-check"]):
        with pytest.raises(ValueError):
            build_evidence(contract, preds, truth, bad_checks, entries, look)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_evidence("not-contract", preds, truth, checks, entries, look)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_evidence(contract, "not-preds", truth, checks, entries, look)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_evidence(contract, preds, "not-truth", checks, entries, look)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_evidence(contract, preds, truth, checks, entries, "not-look")  # type: ignore[arg-type]


def test_build_evidence_look_mismatch_and_synthetic_no_truth(tmp_path: Path) -> None:
    """R8: build_evidence refuses mismatched look digests and stamps synthetic forecasts."""
    ws = open_workspace(tmp_path)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    rec = _make_run_record(run_id=preds.run_id)
    checks = _pass_checks()
    declare(ws, contract, at=_T0)
    look = record_look(ws, contract, evidence_of(preds, truth, rec, (), ("mit",)), at=_T0)
    entries = read_ledger(ws.ledger_path)

    other_truth = make_truth(
        {
            "unit_id": [f"station:u{i}" for i in range(len(_CLUSTERS))],
            "cluster_id": list(_CLUSTERS),
            "truth": [5.0 + i for i in range(len(_CLUSTERS))],
        },
        units="degC",
        synthetic=False,
        label_version="v2",
    )
    with pytest.raises(BundleError):
        build_evidence(contract, _make_preds(run_id="run-other"), truth, checks, entries, look)
    with pytest.raises(BundleError):
        build_evidence(contract, _make_preds(cand_bias=0.5), truth, checks, entries, look)
    with pytest.raises(BundleError):
        build_evidence(contract, preds, other_truth, checks, entries, look)
    with pytest.raises(BundleError):
        build_evidence(contract, preds, None, checks, entries, look)

    syn_preds = make_predictions(
        {
            "unit_id": preds.table.column("unit_id").to_pylist(),
            "cluster_id": preds.table.column("cluster_id").to_pylist(),
            "arm": preds.table.column("arm").to_pylist(),
            "valid_at": preds.table.column("valid_at").to_pylist(),
            "prediction": preds.table.column("prediction").to_pylist(),
        },
        units="degC",
        synthetic=True,
        run_id="run-syn",
    )
    syn_rec = _make_run_record(run_id="run-syn")
    syn_look = record_look(
        ws, contract, evidence_of(syn_preds, None, syn_rec, (), ("mit",)), at=_T0
    )
    _, syn_claim = build_evidence(
        contract, syn_preds, None, checks, read_ledger(ws.ledger_path), syn_look
    )
    assert Stamp.SYNTHETIC in syn_claim.stamps
    assert "demonstration on synthetic data" in syn_claim.wording


def test_write_bundle_members_order_json_hashes_and_determinism(tmp_path: Path) -> None:
    """R8: write_bundle writes MEMBERS in order with exact canonical JSON and manifest hashes."""
    fix = _build_fixture(tmp_path, subdir="w1")
    with zipfile.ZipFile(fix.bundle_path, "r") as zf:
        names = zf.namelist()
        assert names == list(MEMBERS)
        raw_map = {name: zf.read(name) for name in names}

    assert fix.comparison is not None
    assert fix.truth is not None
    expected_json = {
        "contract.json": _indep_json(fix.contract.model_dump(mode="json")),
        "run_record.json": _indep_json(fix.run_record.model_dump(mode="json")),
        "checks.json": _indep_json([c.model_dump(mode="json") for c in fix.claim.checks]),
        "results.json": _indep_json(fix.comparison.model_dump(mode="json")),
        "claims.json": _indep_json(fix.claim.model_dump(mode="json")),
    }
    for member, text in expected_json.items():
        assert raw_map[member].decode("utf-8") == text

    expected_ledger = "".join(f"{e.line()}\n" for e in fix.entries).encode("utf-8")
    assert raw_map["ledger_excerpt.jsonl"] == expected_ledger

    expected_manifest_members = {
        name: {"sha256": _indep_sha256(raw_map[name]), "size": len(raw_map[name])}
        for name in MEMBERS
        if name != "manifest.json"
    }
    expected_manifest_doc = {
        "schema_version": BUNDLE_SCHEMA,
        "package_version": honua_fire.__version__,
        "ledger_head": fix.entries[-1].hash,
        "contract_digest": fix.contract.digest(),
        "run_id": fix.preds.run_id,
        "truth_included": True,
        "truth_digest": fix.truth.digest(),
        "members": expected_manifest_members,
    }
    assert raw_map["manifest.json"].decode("utf-8") == _indep_json(expected_manifest_doc)

    # Determinism: writing a second bundle gives identical bytes (no system clock read)
    second = tmp_path / "out_w1" / "second.firebundle"
    manifest2 = write_bundle(
        second,
        contract=fix.contract,
        predictions=fix.preds,
        truth=fix.truth,
        run_record=fix.run_record,
        checks=fix.checks,
        entries=fix.entries,
        look=fix.look,
    )
    assert manifest2 == Manifest.model_validate_json(raw_map["manifest.json"].decode("utf-8"))
    assert second.read_bytes() == fix.bundle_path.read_bytes()


def test_write_bundle_truth_left_out_and_run_with_no_truth(tmp_path: Path) -> None:
    """R8: truth left out reaches L1_INTACT with a note; forecast with no truth reaches L2."""
    # Case 1: truth exists and is used, but omitted from zip (include_truth=False)
    fix_omit = _build_fixture(tmp_path, with_truth=True, include_truth=False, subdir="omit")
    with zipfile.ZipFile(fix_omit.bundle_path, "r") as zf:
        assert zf.namelist() == [m for m in MEMBERS if m != "truth.parquet"]
        m_doc = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert fix_omit.truth is not None
    assert m_doc["truth_included"] is False
    assert m_doc["truth_digest"] == fix_omit.truth.digest()
    assert "truth.parquet" not in m_doc["members"]

    v_omit = verify_bundle(fix_omit.bundle_path)
    assert v_omit.level == Level.L1_INTACT
    assert v_omit.problems == ()
    assert v_omit.notes == ()
    assert v_omit.verdict is None

    r_omit = replay_bundle(fix_omit.bundle_path)
    assert r_omit.level == Level.L1_INTACT
    assert r_omit.problems == ()
    assert len(r_omit.notes) >= 1
    assert r_omit.verdict == fix_omit.claim.verdict
    assert r_omit.does_not_show == NOT_SHOWN

    # Case 2: forecast run with truth=None
    fix_none = _build_fixture(tmp_path, with_truth=False, include_truth=True, subdir="notruth")
    with zipfile.ZipFile(fix_none.bundle_path, "r") as zf:
        assert zf.namelist() == [m for m in MEMBERS if m != "truth.parquet"]
        assert zf.read("results.json") == b"null"
        m_doc_nt = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert m_doc_nt["truth_included"] is False
    assert m_doc_nt["truth_digest"] is None

    r_none = replay_bundle(fix_none.bundle_path)
    assert r_none.level == Level.L2_RECOMPUTED
    assert r_none.problems == ()
    assert r_none.notes == ()
    assert r_none.verdict == Verdict.FORECAST_NO_TRUTH


def test_write_bundle_refusals_leave_folder_unchanged_and_never_overwrite(tmp_path: Path) -> None:
    """R8: write_bundle refuses every invalid call without creating or overwriting any file."""
    fix = _build_fixture(tmp_path, subdir="refuse_ws")
    folder = tmp_path / "refuse_out"
    folder.mkdir()

    existing = folder / "exists.firebundle"
    existing.write_bytes(b"keep-me-intact")
    dir_target = folder / "dir.firebundle"
    dir_target.mkdir()
    link_target = tmp_path / "outside.bin"
    link_target.write_bytes(b"outside-data")
    sym_existing = folder / "sym.firebundle"
    sym_existing.symlink_to(link_target)
    dangling_target = tmp_path / "must_not_exist.bin"
    sym_dangling = folder / "dangling.firebundle"
    sym_dangling.symlink_to(dangling_target)

    before_names = sorted(p.name for p in folder.iterdir())
    good_dest = folder / "new.firebundle"
    no_result_entries = fix.entries[:-1]
    other_run_rec = _make_run_record(run_id="run-other")
    checks_with_recorded = (
        *fix.checks,
        CheckResult(check="ledger.recorded", status=CheckStatus.PASS),
    )

    bad_calls: tuple[tuple[type[Exception], Any], ...] = (
        (
            ValueError,
            lambda: write_bundle(
                str(good_dest),  # type: ignore[arg-type]
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                folder / "bad.zip",
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                folder / ".firebundle",
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                existing,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                dir_target,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                sym_existing,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                sym_dangling,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                tmp_path / "missing_dir" / "a.firebundle",
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                good_dest,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
                include_truth="true",  # type: ignore[arg-type]
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                good_dest,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record="not-a-record",  # type: ignore[arg-type]
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                good_dest,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=other_run_rec,
                checks=fix.checks,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
        (
            BundleError,
            lambda: write_bundle(
                good_dest,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=fix.checks,
                entries=no_result_entries,
                look=fix.look,
            ),
        ),
        (
            ValueError,
            lambda: write_bundle(
                good_dest,
                contract=fix.contract,
                predictions=fix.preds,
                truth=fix.truth,
                run_record=fix.run_record,
                checks=checks_with_recorded,
                entries=fix.entries,
                look=fix.look,
            ),
        ),
    )

    for exc_type, call in bad_calls:
        with pytest.raises(exc_type):
            call()

    assert sorted(p.name for p in folder.iterdir()) == before_names
    assert existing.read_bytes() == b"keep-me-intact"
    assert link_target.read_bytes() == b"outside-data"
    assert not dangling_target.exists()


def test_write_bundle_removes_partial_file_on_mid_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8: write_bundle removes the partial output file when writing fails halfway."""
    fix = _build_fixture(tmp_path, subdir="partial_ws")
    dest = tmp_path / "partial.firebundle"
    real_writestr = zipfile.ZipFile.writestr
    calls = 0

    def _failing_writestr(
        self: zipfile.ZipFile, zinfo: Any, data: Any, *args: Any, **kwargs: Any
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("simulated mid-write disk error")
        real_writestr(self, zinfo, data, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", _failing_writestr)
    with pytest.raises(OSError, match="simulated mid-write disk error"):
        write_bundle(
            dest,
            contract=fix.contract,
            predictions=fix.preds,
            truth=fix.truth,
            run_record=fix.run_record,
            checks=fix.checks,
            entries=fix.entries,
            look=fix.look,
        )
    assert not dest.exists()


def test_manifest_and_member_model_refusals() -> None:
    """R8: Member and Manifest reject invalid hashes, negative sizes, blanks, and extra keys."""
    with pytest.raises(ValueError):
        Member(sha256="A" * 64, size=10)
    with pytest.raises(ValueError):
        Member(sha256="a" * 63, size=10)
    with pytest.raises(ValueError):
        Member(sha256="a" * 64, size=-1)
    with pytest.raises(ValueError):
        Member(sha256="a" * 64, size=True)

    valid_member = Member(sha256="a" * 64, size=10)
    base: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA,
        "package_version": "0.3.0.dev0",
        "ledger_head": "b" * 64,
        "contract_digest": "c" * 64,
        "run_id": "run-1",
        "truth_included": True,
        "truth_digest": "d" * 64,
        "members": {"contract.json": valid_member},
    }
    assert Manifest(**base).run_id == "run-1"

    bad_overrides: tuple[dict[str, Any], ...] = (
        {"package_version": "   "},
        {"run_id": ""},
        {"ledger_head": "not-hex"},
        {"contract_digest": "C" * 64},
        {"truth_digest": "short"},
        {"truth_included": True, "truth_digest": None},
        {"members": {"  ": valid_member}},
        {"extra_tolerance": 0.5},
    )
    for override in bad_overrides:
        with pytest.raises(ValueError):
            Manifest(**{**base, **override})


def test_verify_bundle_intact_and_top_level_raises(tmp_path: Path) -> None:
    """R8: verify_bundle checks intact bundles and raises on bad path, missing, or huge file."""
    fix = _build_fixture(tmp_path, subdir="verify_ok")
    folder_before = sorted(p.name for p in fix.bundle_path.parent.iterdir())
    receipt = verify_bundle(fix.bundle_path)
    folder_after = sorted(p.name for p in fix.bundle_path.parent.iterdir())

    assert folder_after == folder_before
    assert receipt.level == Level.L1_INTACT
    assert receipt.problems == ()
    assert receipt.notes == ()
    assert receipt.verdict is None
    assert receipt.bundle_sha256 == _indep_sha256(fix.bundle_path.read_bytes())
    assert receipt.contract_digest == fix.contract.digest()
    assert receipt.run_id == fix.preds.run_id
    assert receipt.ledger_head == fix.entries[-1].hash
    assert receipt.does_not_show == NOT_SHOWN

    with pytest.raises(ValueError):
        verify_bundle(str(fix.bundle_path))  # type: ignore[arg-type]
    with pytest.raises(OSError):
        verify_bundle(tmp_path / "does_not_exist.firebundle")

    # Sparse file larger than MAX_BUNDLE_BYTES made with truncate: raises BundleError, not read
    huge = tmp_path / "huge.firebundle"
    with huge.open("wb") as fh:
        fh.truncate(MAX_BUNDLE_BYTES + 1)
    with pytest.raises(BundleError):
        verify_bundle(huge)
    with pytest.raises(BundleError):
        replay_bundle(huge)


def _patch_zip_member_headers(
    raw: bytearray,
    target_name: bytes,
    *,
    file_size: int | None = None,
    crc: int | None = None,
    set_flag_bit: int = 0,
) -> bytearray:
    pos_lh = raw.find(b"PK\x03\x04")
    while pos_lh != -1:
        nlen = struct.unpack_from("<H", raw, pos_lh + 26)[0]
        if bytes(raw[pos_lh + 30 : pos_lh + 30 + nlen]) == target_name:
            if crc is not None:
                raw[pos_lh + 14 : pos_lh + 18] = struct.pack("<I", crc)
            if file_size is not None:
                raw[pos_lh + 22 : pos_lh + 26] = struct.pack("<I", file_size)
            if set_flag_bit:
                flags = struct.unpack_from("<H", raw, pos_lh + 6)[0]
                raw[pos_lh + 6 : pos_lh + 8] = struct.pack("<H", flags | set_flag_bit)
            break
        pos_lh = raw.find(b"PK\x03\x04", pos_lh + 4)
    pos_cd = raw.find(b"PK\x01\x02")
    while pos_cd != -1:
        nlen = struct.unpack_from("<H", raw, pos_cd + 28)[0]
        if bytes(raw[pos_cd + 46 : pos_cd + 46 + nlen]) == target_name:
            if crc is not None:
                raw[pos_cd + 16 : pos_cd + 20] = struct.pack("<I", crc)
            if file_size is not None:
                raw[pos_cd + 24 : pos_cd + 28] = struct.pack("<I", file_size)
            if set_flag_bit:
                flags = struct.unpack_from("<H", raw, pos_cd + 8)[0]
                raw[pos_cd + 8 : pos_cd + 10] = struct.pack("<H", flags | set_flag_bit)
            break
        pos_cd = raw.find(b"PK\x01\x02", pos_cd + 4)
    return raw


def test_verify_bundle_membership_size_and_non_zip_problems(tmp_path: Path) -> None:
    """R8: verify_bundle reports level None for changed, missing, extra, duplicate, or huge."""
    fix = _build_fixture(tmp_path, subdir="verify_struct")
    base = _read_zip_members(fix.bundle_path)

    # 1. Changed member with manifest left as-is (same length so only sha256 differs)
    orig_res = base["results.json"]
    flipped_res = bytearray(orig_res)
    flipped_res[0] = ord("[") if orig_res[0] == ord("{") else ord("{")
    changed_members = {**base, "results.json": bytes(flipped_res)}
    p_changed = _write_raw_zip(
        tmp_path / "changed.firebundle", [(k, changed_members[k]) for k in MEMBERS]
    )
    r_changed = verify_bundle(p_changed)
    assert r_changed.level is None
    assert any("results.json" in msg for msg in r_changed.problems)
    assert r_changed.contract_digest == fix.contract.digest()
    assert replay_bundle(p_changed) == r_changed

    # 2. Missing required member
    p_missing = _write_raw_zip(
        tmp_path / "missing.firebundle", [(k, base[k]) for k in MEMBERS if k != "claims.json"]
    )
    r_missing = verify_bundle(p_missing)
    assert r_missing.level is None
    assert any("claims.json" in msg for msg in r_missing.problems)
    assert r_missing.contract_digest is None

    # 3. Member that does not belong
    p_extra = _write_raw_zip(
        tmp_path / "extra.firebundle",
        [(k, base[k]) for k in MEMBERS] + [("rogue.txt", b"surprise")],
    )
    r_extra = verify_bundle(p_extra)
    assert r_extra.level is None
    assert any("rogue.txt" in msg for msg in r_extra.problems)

    # 4. Duplicate member name
    with pytest.warns(UserWarning, match="Duplicate name"):
        p_dup = _write_raw_zip(
            tmp_path / "dup.firebundle",
            [(k, base[k]) for k in MEMBERS] + [("results.json", base["results.json"])],
        )
    r_dup = verify_bundle(p_dup)
    assert r_dup.level is None
    assert any("results.json" in msg for msg in r_dup.problems)

    # 5. Member larger than MAX_MEMBER_BYTES (written from zeros so compressed zip stays small)
    p_big_member = tmp_path / "big_member.firebundle"
    with zipfile.ZipFile(p_big_member, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k in MEMBERS:
            if k == "results.json":
                with zf.open("results.json", "w", force_zip64=True) as stream:
                    chunk = b"\x00" * (1024 * 1024)
                    for _ in range(MAX_MEMBER_BYTES // len(chunk)):
                        stream.write(chunk)
                    stream.write(b"\x00")
            else:
                zf.writestr(k, base[k])
    r_big = verify_bundle(p_big_member)
    assert r_big.level is None
    assert any(
        "results.json" in msg and "exceeds MAX_MEMBER_BYTES" in msg for msg in r_big.problems
    )

    # 6. Combined stated sizes > MAX_BUNDLE_BYTES (five 220 MiB zero members)
    p_big_total = tmp_path / "big_total.firebundle"
    big_names = {"contract.json", "run_record.json", "checks.json", "results.json", "claims.json"}
    with zipfile.ZipFile(p_big_total, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        chunk = b"\x00" * (1024 * 1024)
        for k in MEMBERS:
            if k in big_names:
                with zf.open(k, "w", force_zip64=True) as stream:
                    for _ in range(220):
                        stream.write(chunk)
            else:
                zf.writestr(k, base[k])
    r_big_tot = verify_bundle(p_big_total)
    assert r_big_tot.level is None
    assert any(
        name in msg and "combined stated sizes exceed MAX_BUNDLE_BYTES" in msg
        for msg in r_big_tot.problems
        for name in big_names
    )

    # 7. Not a zip file
    p_nozip = tmp_path / "not_a_zip.firebundle"
    p_nozip.write_bytes(b"this is definitely not a zip file")
    r_nozip = verify_bundle(p_nozip)
    assert r_nozip.level is None
    assert r_nozip.problems
    assert r_nozip.bundle_sha256 == _indep_sha256(p_nozip.read_bytes())
    assert r_nozip.contract_digest is None


def test_verify_bundle_lying_size_encrypted_and_compression_problems(tmp_path: Path) -> None:
    """R8: verify_bundle catches members yielding wrong size, encrypted flags, and bad methods."""
    fix = _build_fixture(tmp_path, subdir="verify_zip_tricks")
    base = _read_zip_members(fix.bundle_path)
    target_name = b"claims.json"
    orig_len = len(base["claims.json"])

    # 1. Deflated member yielding fewer bytes than stated
    p_fewer = _write_raw_zip(tmp_path / "fewer.firebundle", [(k, base[k]) for k in MEMBERS])
    p_fewer.write_bytes(
        _patch_zip_member_headers(
            bytearray(p_fewer.read_bytes()), target_name, file_size=orig_len + 50
        )
    )
    r_fewer = verify_bundle(p_fewer)
    assert r_fewer.level is None
    assert any("claims.json" in msg for msg in r_fewer.problems)

    # 2. Deflated member yielding more bytes than stated (forged CRC of prefix and prefix+1)
    smaller = 20
    for suffix, crc_len in (("crc20", smaller), ("crc21", smaller + 1)):
        p_more = _write_raw_zip(
            tmp_path / f"more_{suffix}.firebundle", [(k, base[k]) for k in MEMBERS]
        )
        forged_crc = zlib.crc32(base["claims.json"][:crc_len]) & 0xFFFFFFFF
        p_more.write_bytes(
            _patch_zip_member_headers(
                bytearray(p_more.read_bytes()), target_name, file_size=smaller, crc=forged_crc
            )
        )
        r_more = verify_bundle(p_more)
        assert r_more.level is None
        expected = (
            "yielded more bytes than stated" if suffix == "crc21" else "Bad CRC-32"
        )
        assert any("claims.json" in msg and expected in msg for msg in r_more.problems)

    # 3. Stored member whose file_size differs from compress_size
    p_stored = _write_raw_zip(
        tmp_path / "stored_lie.firebundle",
        [(k, base[k]) for k in MEMBERS],
        compression=zipfile.ZIP_STORED,
    )
    p_stored.write_bytes(
        _patch_zip_member_headers(bytearray(p_stored.read_bytes()), target_name, file_size=smaller)
    )
    r_stored = verify_bundle(p_stored)
    assert r_stored.level is None
    assert any("claims.json" in msg for msg in r_stored.problems)

    # 4. Encrypted member flag set
    p_enc = _write_raw_zip(tmp_path / "enc.firebundle", [(k, base[k]) for k in MEMBERS])
    p_enc.write_bytes(
        _patch_zip_member_headers(bytearray(p_enc.read_bytes()), target_name, set_flag_bit=0x1)
    )
    r_enc = verify_bundle(p_enc)
    assert r_enc.level is None
    assert any("claims.json" in msg for msg in r_enc.problems)

    # 5. Unsupported compression method (BZIP2)
    p_bzip = _write_raw_zip(
        tmp_path / "bzip.firebundle",
        [(k, base[k]) for k in MEMBERS],
        compression=zipfile.ZIP_BZIP2,
    )
    r_bzip = verify_bundle(p_bzip)
    assert r_bzip.level is None
    assert any("manifest.json" in msg for msg in r_bzip.problems)


def test_verify_bundle_manifest_problems_name_member(tmp_path: Path) -> None:
    """R8: verify_bundle rejects non-canonical, extra-key, absent-member, wrong-size manifests."""
    fix = _build_fixture(tmp_path, subdir="verify_manifest")
    base = _read_zip_members(fix.bundle_path)
    m_doc = json.loads(base["manifest.json"].decode("utf-8"))

    # 1. Non-canonical manifest (pretty printed with spaces)
    non_canon = dict(base)
    non_canon["manifest.json"] = json.dumps(m_doc, indent=2, sort_keys=True).encode("utf-8")
    p_nc = _write_raw_zip(tmp_path / "m_nc.firebundle", [(k, non_canon[k]) for k in MEMBERS])
    r_nc = verify_bundle(p_nc)
    assert r_nc.level is None
    assert any("manifest.json" in msg for msg in r_nc.problems)
    assert r_nc.contract_digest is None

    # 2. Manifest with duplicate key
    dup_m = dict(base)
    raw_m = base["manifest.json"].decode("utf-8")
    dup_m["manifest.json"] = (raw_m[:-1] + ',"run_id":"run-b1"}').encode("utf-8")
    p_dup_m = _write_raw_zip(tmp_path / "m_dup.firebundle", [(k, dup_m[k]) for k in MEMBERS])
    r_dup_m = verify_bundle(p_dup_m)
    assert r_dup_m.level is None
    assert any("manifest.json" in msg for msg in r_dup_m.problems)

    # 3. Manifest with a further key such as a tolerance
    extra_key_doc = {**m_doc, "replay_rel_tol": 100.0}
    extra_key_map = {**base, "manifest.json": _indep_json(extra_key_doc).encode("utf-8")}
    p_extra_k = _write_raw_zip(
        tmp_path / "m_extra_key.firebundle", [(k, extra_key_map[k]) for k in MEMBERS]
    )
    r_extra_k = verify_bundle(p_extra_k)
    assert r_extra_k.level is None
    assert any("manifest.json" in msg for msg in r_extra_k.problems)
    assert r_extra_k.contract_digest is None

    # 4. Manifest lists a member that is absent from zip (truth.parquet omitted but listed)
    p_absent = _write_raw_zip(
        tmp_path / "m_absent.firebundle", [(k, base[k]) for k in MEMBERS if k != "truth.parquet"]
    )
    r_absent = verify_bundle(p_absent)
    assert r_absent.level is None
    assert any("truth.parquet" in msg for msg in r_absent.problems)
    assert r_absent.contract_digest == fix.contract.digest()

    # 5. Manifest omits a present member
    omit_doc = {
        **m_doc,
        "members": {k: v for k, v in m_doc["members"].items() if k != "checks.json"},
    }
    p_omit = _write_raw_zip(
        tmp_path / "m_omit.firebundle",
        [
            (k, _indep_json(omit_doc).encode("utf-8") if k == "manifest.json" else base[k])
            for k in MEMBERS
        ],
    )
    r_omit = verify_bundle(p_omit)
    assert r_omit.level is None
    assert any("checks.json" in msg for msg in r_omit.problems)

    # 6. Manifest with wrong size (hash right, size altered)
    wrong_sz_members = {k: dict(v) for k, v in m_doc["members"].items()}
    wrong_sz_members["contract.json"]["size"] += 1
    wrong_sz_doc = {**m_doc, "members": wrong_sz_members}
    p_wsz = _write_raw_zip(
        tmp_path / "m_wsz.firebundle",
        [
            (k, _indep_json(wrong_sz_doc).encode("utf-8") if k == "manifest.json" else base[k])
            for k in MEMBERS
        ],
    )
    r_wsz = verify_bundle(p_wsz)
    assert r_wsz.level is None
    assert any("contract.json" in msg for msg in r_wsz.problems)

    # 7. Manifest truth_included=False when truth.parquet is present
    bad_ti_doc = {**m_doc, "truth_included": False}
    p_ti = _write_raw_zip(
        tmp_path / "m_ti.firebundle",
        [
            (k, _indep_json(bad_ti_doc).encode("utf-8") if k == "manifest.json" else base[k])
            for k in MEMBERS
        ],
    )
    r_ti = verify_bundle(p_ti)
    assert r_ti.level is None
    assert any("truth.parquet" in msg for msg in r_ti.problems)

    # 8. Manifest with NaN constant or invalid UTF-8 bytes
    for label, bad_bytes in (
        ("nan", base["manifest.json"].replace(b"true", b"NaN", 1)),
        ("utf8", b"\xff\xfe"),
    ):
        p_bad = _write_raw_zip(
            tmp_path / f"m_{label}.firebundle",
            [(k, bad_bytes if k == "manifest.json" else base[k]) for k in MEMBERS],
        )
        r_bad = verify_bundle(p_bad)
        assert r_bad.level is None
        assert any("manifest.json" in msg for msg in r_bad.problems)


def test_replay_bundle_intact_reaches_l2_and_writes_no_files(tmp_path: Path) -> None:
    """R8: replay_bundle reaches L2_RECOMPUTED on an intact bundle and writes nothing."""
    fix = _build_fixture(tmp_path, subdir="replay_ok")
    folder = fix.bundle_path.parent
    before = sorted(p.name for p in folder.iterdir())
    v_rcpt = verify_bundle(fix.bundle_path)
    r_rcpt = replay_bundle(fix.bundle_path)
    after = sorted(p.name for p in folder.iterdir())

    assert before == after
    assert v_rcpt.level == Level.L1_INTACT
    assert r_rcpt.level == Level.L2_RECOMPUTED
    assert r_rcpt.problems == ()
    assert r_rcpt.notes == ()
    assert r_rcpt.verdict == fix.claim.verdict
    assert r_rcpt.bundle_sha256 == v_rcpt.bundle_sha256
    assert r_rcpt.contract_digest == fix.contract.digest()
    assert r_rcpt.run_id == fix.preds.run_id
    assert r_rcpt.ledger_head == fix.entries[-1].hash
    assert r_rcpt.does_not_show == NOT_SHOWN


def _tamper_results_and_claim(base: dict[str, bytes], dest: Path) -> tuple[Path, str]:
    r_doc = json.loads(base["results.json"].decode("utf-8"))
    r_doc["effect"] = r_doc["effect"] + 1.0
    c_doc = json.loads(base["claims.json"].decode("utf-8"))
    c_doc["effect"] = c_doc["effect"] + 1.0
    c_bytes = _indep_json(c_doc).encode("utf-8")
    lines = base["ledger_excerpt.jsonl"].decode("utf-8").splitlines()
    res_doc = json.loads(lines[-1])
    res_doc["payload"]["claim_digest"] = _indep_sha256(c_bytes)
    new_res, new_head = _indep_ledger_line(
        res_doc["seq"],
        res_doc["ts"],
        "result",
        res_doc["contract_digest"],
        res_doc["payload"],
        res_doc["prev"],
    )
    p = _write_rehashed_bundle(
        base,
        dest,
        replacements={
            "results.json": _indep_json(r_doc).encode("utf-8"),
            "claims.json": c_bytes,
            "ledger_excerpt.jsonl": ("\n".join([*lines[:-1], new_res]) + "\n").encode("utf-8"),
        },
        manifest_updates={"ledger_head": new_head},
    )
    return p, "results.json"


def _tamper_cut_result_line(base: dict[str, bytes], dest: Path) -> tuple[Path, str]:
    lines = base["ledger_excerpt.jsonl"].decode("utf-8").splitlines()
    cut_lines = lines[:-1]
    prev_head = json.loads(cut_lines[-1])["hash"]
    p = _write_rehashed_bundle(
        base,
        dest,
        replacements={"ledger_excerpt.jsonl": ("\n".join(cut_lines) + "\n").encode("utf-8")},
        manifest_updates={"ledger_head": prev_head},
    )
    return p, "ledger_excerpt.jsonl"


def _tamper_edited_ledger(base: dict[str, bytes], dest: Path) -> tuple[Path, str]:
    lines = base["ledger_excerpt.jsonl"].decode("utf-8").splitlines()
    doc = json.loads(lines[-1])
    doc["ts"] = "2026-07-02T00:00:00.000000Z"
    edited = ("\n".join([*lines[:-1], _indep_json(doc)]) + "\n").encode("utf-8")
    return _write_rehashed_bundle(
        base, dest, replacements={"ledger_excerpt.jsonl": edited}
    ), "ledger_excerpt.jsonl"


def _tamper_spaced_json(base: dict[str, bytes], dest: Path, member: str) -> tuple[Path, str]:
    doc = json.loads(base[member].decode("utf-8"))
    spaced = json.dumps(doc, indent=2, sort_keys=True).encode("utf-8")
    return _write_rehashed_bundle(base, dest, replacements={member: spaced}), member


def _tamper_parquet(
    base: dict[str, bytes],
    dest: Path,
    *,
    kind: str,
    run_id: str,
    update_manifest: bool,
) -> tuple[Path, str]:
    buf = io.BytesIO()
    if kind == "pred":
        write_predictions(_make_preds(run_id=run_id, perturb_first=0.5), buf)
        return _write_rehashed_bundle(
            base, dest, replacements={"predictions.parquet": buf.getvalue()}
        ), "predictions.parquet"
    t_mod = _make_truth(perturb_first=0.5)
    write_truth(t_mod, buf)
    updates = {"truth_digest": t_mod.digest()} if update_manifest else None
    return _write_rehashed_bundle(
        base, dest, replacements={"truth.parquet": buf.getvalue()}, manifest_updates=updates
    ), "truth.parquet"


def _build_rehashed_tamper(
    case: str, fix: _BundleFixture, base: dict[str, bytes], dest: Path
) -> tuple[Path, str]:
    """Build a tampered bundle with every manifest hash put right."""
    spaced_cases = {
        "json_with_spaces_results": "results.json",
        "json_with_spaces_contract": "contract.json",
        "json_with_spaces_checks": "checks.json",
        "json_with_spaces_claims": "claims.json",
        "json_with_spaces_run_record": "run_record.json",
    }
    if case in spaced_cases:
        return _tamper_spaced_json(base, dest, spaced_cases[case])

    builders: dict[str, Any] = {
        "results_raised": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "results.json": _indep_json(
                        {
                            **json.loads(base["results.json"].decode()),
                            "effect": json.loads(base["results.json"].decode())["effect"] + 1.0,
                        }
                    ).encode()
                },
            ),
            "results.json",
        ),
        "claim_verdict_changed": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "claims.json": _indep_json(
                        {
                            **json.loads(base["claims.json"].decode()),
                            "verdict": Verdict.INCONCLUSIVE.value,
                        }
                    ).encode()
                },
            ),
            "ledger_excerpt.jsonl",
        ),
        "results_and_claim_raised_together": lambda: _tamper_results_and_claim(base, dest),
        "one_prediction_changed": lambda: _tamper_parquet(
            base, dest, kind="pred", run_id=fix.preds.run_id, update_manifest=False
        ),
        "one_truth_changed": lambda: _tamper_parquet(
            base, dest, kind="truth", run_id=fix.preds.run_id, update_manifest=False
        ),
        "one_truth_changed_manifest_updated": lambda: _tamper_parquet(
            base, dest, kind="truth", run_id=fix.preds.run_id, update_manifest=True
        ),
        "stored_check_changed": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "checks.json": _indep_json(
                        [
                            {**c, "status": "FAIL", "reason": "tampered"} if i == 0 else c
                            for i, c in enumerate(json.loads(base["checks.json"].decode()))
                        ]
                    ).encode()
                },
            ),
            "claims.json",
        ),
        "stored_ledger_check_removed": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "checks.json": _indep_json(
                        [
                            c
                            for c in json.loads(base["checks.json"].decode())
                            if c["check"] != "ledger.recorded"
                        ]
                    ).encode()
                },
            ),
            "checks.json",
        ),
        "other_run_record": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "run_record.json": _indep_json(
                        _make_run_record(run_id="run-someone-else").model_dump(mode="json")
                    ).encode()
                },
            ),
            "run_record.json",
        ),
        "other_predictions_run_id": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "predictions.parquet": (
                        lambda b: (
                            write_predictions(_make_preds(run_id="run-other"), b),
                            b.getvalue(),
                        )[1]
                    )(io.BytesIO())
                },
            ),
            "predictions.parquet",
        ),
        "other_claim_run_id": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "claims.json": _indep_json(
                        {**json.loads(base["claims.json"].decode()), "run_id": "run-other"}
                    ).encode()
                },
            ),
            "claims.json",
        ),
        "ledger_head_mismatch": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                manifest_updates={
                    "ledger_head": json.loads(
                        base["ledger_excerpt.jsonl"].decode().splitlines()[0]
                    )["hash"]
                },
            ),
            "ledger_excerpt.jsonl",
        ),
        "other_contract": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "contract.json": _make_contract(
                        contract_id="c-other", question="Different question?"
                    )
                    .canonical_json()
                    .encode()
                },
            ),
            "contract.json",
        ),
        "other_contract_manifest_updated": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "contract.json": _make_contract(
                        contract_id="c-other", question="Different question?"
                    )
                    .canonical_json()
                    .encode()
                },
                manifest_updates={
                    "contract_digest": _make_contract(
                        contract_id="c-other", question="Different question?"
                    ).digest()
                },
            ),
            "ledger_excerpt.jsonl",
        ),
        "result_line_cut_head_moved_back": lambda: _tamper_cut_result_line(base, dest),
        "edited_ledger_line": lambda: _tamper_edited_ledger(base, dest),
        "empty_ledger": lambda: (
            _write_rehashed_bundle(base, dest, replacements={"ledger_excerpt.jsonl": b""}),
            "ledger_excerpt.jsonl",
        ),
        "int_field_changed": lambda: (
            _write_rehashed_bundle(
                base,
                dest,
                replacements={
                    "results.json": _indep_json(
                        {
                            **json.loads(base["results.json"].decode()),
                            "wins": json.loads(base["results.json"].decode())["wins"] - 1,
                            "losses": json.loads(base["results.json"].decode())["losses"] + 1,
                        }
                    ).encode()
                },
            ),
            "wins",
        ),
        "results_null_with_truth": lambda: (
            _write_rehashed_bundle(base, dest, replacements={"results.json": b"null"}),
            "results.json",
        ),
        "corrupt_predictions_parquet": lambda: (
            _write_rehashed_bundle(
                base, dest, replacements={"predictions.parquet": b"not-parquet"}
            ),
            "predictions.parquet",
        ),
        "corrupt_truth_parquet": lambda: (
            _write_rehashed_bundle(base, dest, replacements={"truth.parquet": b"not-parquet"}),
            "truth.parquet",
        ),
        "checks_not_a_list": lambda: (
            _write_rehashed_bundle(base, dest, replacements={"checks.json": b"{}"}),
            "checks.json",
        ),
    }
    res: tuple[Path, str] = builders[case]()
    return res


@pytest.mark.parametrize(
    "case",
    [
        "results_raised",
        "claim_verdict_changed",
        "results_and_claim_raised_together",
        "one_prediction_changed",
        "one_truth_changed",
        "one_truth_changed_manifest_updated",
        "stored_check_changed",
        "stored_ledger_check_removed",
        "other_run_record",
        "other_predictions_run_id",
        "other_claim_run_id",
        "ledger_head_mismatch",
        "other_contract",
        "other_contract_manifest_updated",
        "result_line_cut_head_moved_back",
        "edited_ledger_line",
        "empty_ledger",
        "json_with_spaces_results",
        "json_with_spaces_contract",
        "json_with_spaces_checks",
        "json_with_spaces_claims",
        "json_with_spaces_run_record",
        "int_field_changed",
        "results_null_with_truth",
        "corrupt_predictions_parquet",
        "corrupt_truth_parquet",
        "checks_not_a_list",
    ],
)
def test_replay_bundle_rehashed_tampering_stays_at_l1_intact(tmp_path: Path, case: str) -> None:
    """R8: tampered bundles with every manifest hash recomputed stay at L1_INTACT with a problem."""
    fix = _build_fixture(tmp_path, subdir=f"t_{case}")
    base = _read_zip_members(fix.bundle_path)
    tampered, expected_substr = _build_rehashed_tamper(
        case, fix, base, tmp_path / f"{case}.firebundle"
    )

    v_rcpt = verify_bundle(tampered)
    assert v_rcpt.level == Level.L1_INTACT
    assert v_rcpt.problems == ()

    r_rcpt = replay_bundle(tampered)
    assert r_rcpt.level == Level.L1_INTACT
    assert r_rcpt.problems
    assert any(expected_substr in msg for msg in r_rcpt.problems), r_rcpt.problems


def test_replay_bundle_tolerances_within_and_beyond(tmp_path: Path) -> None:
    """R8: numbers moved within replay tolerances reach L2_RECOMPUTED; larger shifts stay L1."""
    # Relative tolerance on a non-zero effect
    fix_nz = _build_fixture(tmp_path, cand_bias=0.0, base_bias=1.0, subdir="tol_nz")
    base_nz = _read_zip_members(fix_nz.bundle_path)
    r_doc = json.loads(base_nz["results.json"].decode("utf-8"))
    orig_eff = r_doc["effect"]
    assert abs(orig_eff) > 0.5

    # Within REPLAY_REL_TOL (moved in both results.json and claims.json, ledger result updated)
    delta_in = 0.5 * REPLAY_REL_TOL * abs(orig_eff)
    r_in = {**r_doc, "effect": orig_eff + delta_in}
    c_doc = json.loads(base_nz["claims.json"].decode("utf-8"))
    c_in = {**c_doc, "effect": orig_eff + delta_in}
    c_in_bytes = _indep_json(c_in).encode("utf-8")
    lines = base_nz["ledger_excerpt.jsonl"].decode("utf-8").splitlines()
    res_doc = json.loads(lines[-1])
    res_doc["payload"]["claim_digest"] = _indep_sha256(c_in_bytes)
    new_res, new_head = _indep_ledger_line(
        res_doc["seq"],
        res_doc["ts"],
        "result",
        res_doc["contract_digest"],
        res_doc["payload"],
        res_doc["prev"],
    )
    p_rel_in = _write_rehashed_bundle(
        base_nz,
        tmp_path / "rel_in.firebundle",
        replacements={
            "results.json": _indep_json(r_in).encode("utf-8"),
            "claims.json": c_in_bytes,
            "ledger_excerpt.jsonl": ("\n".join([*lines[:-1], new_res]) + "\n").encode("utf-8"),
        },
        manifest_updates={"ledger_head": new_head},
    )
    rcpt_rel_in = replay_bundle(p_rel_in)
    assert rcpt_rel_in.level == Level.L2_RECOMPUTED
    assert rcpt_rel_in.problems == ()

    # Beyond REPLAY_REL_TOL
    delta_out = 5.0 * REPLAY_REL_TOL * abs(orig_eff)
    r_out = {**r_doc, "effect": orig_eff + delta_out}
    p_rel_out = _write_rehashed_bundle(
        base_nz,
        tmp_path / "rel_out.firebundle",
        replacements={"results.json": _indep_json(r_out).encode("utf-8")},
    )
    rcpt_rel_out = replay_bundle(p_rel_out)
    assert rcpt_rel_out.level == Level.L1_INTACT
    assert any("results.json" in msg and "effect" in msg for msg in rcpt_rel_out.problems)

    # Absolute tolerance on an exact-zero effect (cand_bias == base_bias == 0.0)
    fix_zero = _build_fixture(tmp_path, cand_bias=0.0, base_bias=0.0, subdir="tol_zero")
    base_z = _read_zip_members(fix_zero.bundle_path)
    rz_doc = json.loads(base_z["results.json"].decode("utf-8"))
    assert rz_doc["effect"] == 0.0

    p_abs_in = _write_rehashed_bundle(
        base_z,
        tmp_path / "abs_in.firebundle",
        replacements={
            "results.json": _indep_json({**rz_doc, "effect": 0.5 * REPLAY_ABS_TOL}).encode()
        },
    )
    assert replay_bundle(p_abs_in).level == Level.L2_RECOMPUTED

    p_abs_out = _write_rehashed_bundle(
        base_z,
        tmp_path / "abs_out.firebundle",
        replacements={
            "results.json": _indep_json({**rz_doc, "effect": 5.0 * REPLAY_ABS_TOL}).encode()
        },
    )
    rcpt_abs_out = replay_bundle(p_abs_out)
    assert rcpt_abs_out.level == Level.L1_INTACT
    assert any("results.json" in msg and "effect" in msg for msg in rcpt_abs_out.problems)


def _set_central_dir_flag_bit(
    raw: bytearray, bit: int, *, target_name: bytes | None = None
) -> bytearray:
    pos_cd = raw.find(b"PK\x01\x02")
    while pos_cd != -1:
        nlen = struct.unpack_from("<H", raw, pos_cd + 28)[0]
        name = bytes(raw[pos_cd + 46 : pos_cd + 46 + nlen])
        if target_name is None or name == target_name:
            flags = struct.unpack_from("<H", raw, pos_cd + 8)[0]
            raw[pos_cd + 8 : pos_cd + 10] = struct.pack("<H", flags | bit)
        pos_cd = raw.find(b"PK\x01\x02", pos_cd + 4)
    return raw


def test_verify_bundle_refuses_central_directory_encrypted_bit_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R8: verify_bundle refuses zips with central-dir encrypted bit before opening entries."""
    fix = _build_fixture(tmp_path, subdir="enc_cd")
    orig_bytes = fix.bundle_path.read_bytes()

    # Non-encryption flag bit (bit 1, deflate hint) in central directory is still accepted
    p_non_enc = tmp_path / "non_enc_flag.firebundle"
    p_non_enc.write_bytes(
        _set_central_dir_flag_bit(bytearray(orig_bytes), 0x2, target_name=b"claims.json")
    )
    r_non_enc = verify_bundle(p_non_enc)
    assert r_non_enc.level == Level.L1_INTACT
    assert r_non_enc.problems == ()

    # Encrypted bit (bit 0) in central directory must be refused before ZipFile.open is ever called
    def _forbid_open(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("verify_bundle must refuse encrypted entries before opening members")

    monkeypatch.setattr(zipfile.ZipFile, "open", _forbid_open)

    p_enc_all = tmp_path / "enc_all_cd.firebundle"
    p_enc_all.write_bytes(_set_central_dir_flag_bit(bytearray(orig_bytes), 0x1))
    r_all = verify_bundle(p_enc_all)
    assert r_all.level is None
    for member in MEMBERS:
        assert any(member in msg and "encrypted" in msg.lower() for msg in r_all.problems)

    p_enc_one = tmp_path / "enc_one_cd.firebundle"
    p_enc_one.write_bytes(
        _set_central_dir_flag_bit(bytearray(orig_bytes), 0x1, target_name=b"claims.json")
    )
    r_one = verify_bundle(p_enc_one)
    assert r_one.level is None
    assert any("claims.json" in msg and "encrypted" in msg.lower() for msg in r_one.problems)


def _build_fixture_with_exact_effect(
    tmp_path: Path, subdir: str, target_effect: float
) -> _BundleFixture:
    ws_dir = tmp_path / subdir
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws = open_workspace(ws_dir)
    contract = _make_contract()
    offsets = (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1)
    uids: list[str] = []
    cids: list[str] = []
    arms: list[str] = []
    valids: list[datetime] = []
    vals: list[float] = []
    for i, (cid, off) in enumerate(zip(_CLUSTERS, offsets, strict=True)):
        true_v = 10.0 + i * 0.5
        for arm, val in (("cand", true_v), ("base", true_v + target_effect + off)):
            uids.append(f"station:u{i}")
            cids.append(cid)
            arms.append(arm)
            valids.append(_T0)
            vals.append(val)
    preds = make_predictions(
        {"unit_id": uids, "cluster_id": cids, "arm": arms, "valid_at": valids, "prediction": vals},
        units="degC",
        synthetic=False,
        run_id="run-intfloat",
    )
    truth = _make_truth()
    run_record = _make_run_record(run_id=preds.run_id)
    checks = _pass_checks()
    declare(ws, contract, at=_T0)
    ev = evidence_of(preds, truth, run_record, (), ("apache-2.0", "mit"))
    look = record_look(ws, contract, ev, at=_T0 + timedelta(minutes=1))
    entries_pre = read_ledger(ws.ledger_path)
    comparison, claim = build_evidence(contract, preds, truth, checks, entries_pre, look)
    record_result(ws, claim, look, at=_T0 + timedelta(minutes=2))
    entries = read_ledger(ws.ledger_path)
    b_dir = tmp_path / f"out_{subdir}"
    b_dir.mkdir(parents=True, exist_ok=True)
    b_path = b_dir / "evidence.firebundle"
    write_bundle(
        b_path,
        contract=contract,
        predictions=preds,
        truth=truth,
        run_record=run_record,
        checks=checks,
        entries=entries,
        look=look,
    )
    return _BundleFixture(
        contract=contract,
        preds=preds,
        truth=truth,
        run_record=run_record,
        checks=checks,
        entries=entries,
        look=look,
        comparison=comparison,
        claim=claim,
        bundle_path=b_path,
    )


def test_replay_bundle_compares_stored_whole_number_against_recomputed_float(
    tmp_path: Path,
) -> None:
    """R8: step 5 accepts stored int 2 near recomputed float 2 and refuses it against 2.1."""
    # Stored int 2 against recomputed float within REPLAY_REL_TOL of 2 -> L2_RECOMPUTED
    fix_close = _build_fixture_with_exact_effect(tmp_path, "int_close", 2.0 + 1e-10)
    base_close = _read_zip_members(fix_close.bundle_path)
    r_close_doc = json.loads(base_close["results.json"].decode("utf-8"))
    assert type(r_close_doc["effect"]) is float
    assert r_close_doc["effect"] != 2.0
    assert abs(r_close_doc["effect"] - 2.0) < REPLAY_REL_TOL * 2.0

    r_close_int_bytes = _indep_json({**r_close_doc, "effect": 2}).encode("utf-8")
    assert b'"effect":2,' in r_close_int_bytes
    assert type(json.loads(r_close_int_bytes.decode("utf-8"))["effect"]) is int

    p_close = _write_rehashed_bundle(
        base_close,
        tmp_path / "stored_int_2_close.firebundle",
        replacements={"results.json": r_close_int_bytes},
    )
    rcpt_close = replay_bundle(p_close)
    assert rcpt_close.level == Level.L2_RECOMPUTED
    assert rcpt_close.problems == ()

    # Stored int 2 against recomputed float 2.1 -> L1_INTACT with a problem on results.json effect
    fix_far = _build_fixture_with_exact_effect(tmp_path, "int_far", 2.1)
    base_far = _read_zip_members(fix_far.bundle_path)
    r_far_doc = json.loads(base_far["results.json"].decode("utf-8"))
    assert r_far_doc["effect"] == pytest.approx(2.1)

    r_far_int_bytes = _indep_json({**r_far_doc, "effect": 2}).encode("utf-8")
    assert b'"effect":2,' in r_far_int_bytes
    assert type(json.loads(r_far_int_bytes.decode("utf-8"))["effect"]) is int

    p_far = _write_rehashed_bundle(
        base_far,
        tmp_path / "stored_int_2_far.firebundle",
        replacements={"results.json": r_far_int_bytes},
    )
    rcpt_far = replay_bundle(p_far)
    assert rcpt_far.level == Level.L1_INTACT
    assert any("results.json" in msg and "effect" in msg for msg in rcpt_far.problems)


def test_write_bundle_v9_refusals_record_digest_and_result_look_hash(tmp_path: Path) -> None:
    """R8: write_bundle refuses a changed run_record digest or result naming another look."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    contract = _make_contract()
    preds = _make_preds()
    truth = _make_truth()
    rec = _make_run_record(run_id=preds.run_id)
    checks = _pass_checks()
    ev = evidence_of(preds, truth, rec, (), ("mit",))

    declare(ws, contract, at=_T0)
    look1 = record_look(ws, contract, ev, at=_T0 + timedelta(minutes=1))
    _, claim1 = build_evidence(contract, preds, truth, checks, read_ledger(ws.ledger_path), look1)
    record_result(ws, claim1, look1, at=_T0 + timedelta(minutes=2))
    # A second equal look with no result line pointing to look2.hash
    look2 = record_look(ws, contract, ev, at=_T0 + timedelta(minutes=3))
    entries = read_ledger(ws.ledger_path)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    dest = out_dir / "refused.firebundle"

    # 1. Refusal: run_record digest differs from look record_digest (changed seed)
    altered_rec = rec.model_copy(update={"seed": 999})
    assert altered_rec.digest() != rec.digest()
    with pytest.raises(BundleError):
        write_bundle(
            dest,
            contract=contract,
            predictions=preds,
            truth=truth,
            run_record=altered_rec,
            checks=checks,
            entries=entries,
            look=look1,
        )
    assert not dest.exists()

    # 2. Refusal: result line in ledger names look1.hash, not look2.hash
    with pytest.raises(BundleError):
        write_bundle(
            dest,
            contract=contract,
            predictions=preds,
            truth=truth,
            run_record=rec,
            checks=checks,
            entries=entries,
            look=look2,
        )
    assert not dest.exists()


def test_replay_bundle_refuses_look_digest_mismatches_in_record_predictions_and_truth(
    tmp_path: Path,
) -> None:
    """R8: replay_bundle stays at L1_INTACT when look digests disagree with bundle members."""
    fix = _build_fixture(tmp_path, subdir="mismatch_ws")
    base_members = _read_zip_members(fix.bundle_path)

    # 1. Changed run_record.json (seed, code_digest, input digest) -> problem names run_record.json
    for label, rec_update in (
        ("seed", {"seed": 777}),
        ("code_digest", {"code_digest": "f" * 64}),
        (
            "input_digest",
            {"inputs": (fix.run_record.inputs[0].model_copy(update={"digest": "e" * 64}),)},
        ),
    ):
        altered = fix.run_record.model_copy(update=rec_update)
        p_rec = _write_rehashed_bundle(
            base_members,
            tmp_path / f"bad_rec_{label}.firebundle",
            replacements={"run_record.json": _indep_json(altered.model_dump(mode="json")).encode()},
        )
        rcpt = replay_bundle(p_rec)
        assert rcpt.level == Level.L1_INTACT
        assert any("run_record.json" in msg for msg in rcpt.problems)

    # 2. Different predictions.parquet -> problem names predictions.parquet
    other_preds = _make_preds(cand_bias=0.25, base_bias=1.0)
    buf_p = io.BytesIO()
    write_predictions(other_preds, buf_p)
    p_preds = _write_rehashed_bundle(
        base_members,
        tmp_path / "bad_preds.firebundle",
        replacements={"predictions.parquet": buf_p.getvalue()},
    )
    rcpt_p = replay_bundle(p_preds)
    assert rcpt_p.level == Level.L1_INTACT
    assert any("predictions.parquet" in msg for msg in rcpt_p.problems)

    # 3. Different truth.parquet (manifest truth_digest updated) -> names truth.parquet
    other_truth = make_truth(
        {
            "unit_id": [f"station:u{i}" for i in range(len(_CLUSTERS))],
            "cluster_id": list(_CLUSTERS),
            "truth": [20.0 + i for i in range(len(_CLUSTERS))],
        },
        units="degC",
        synthetic=False,
        label_version="v1",
    )
    buf_t = io.BytesIO()
    write_truth(other_truth, buf_t)
    p_truth = _write_rehashed_bundle(
        base_members,
        tmp_path / "bad_truth.firebundle",
        replacements={"truth.parquet": buf_t.getvalue()},
        manifest_updates={"truth_digest": other_truth.digest()},
    )
    rcpt_t = replay_bundle(p_truth)
    assert rcpt_t.level == Level.L1_INTACT
    assert any("truth.parquet" in msg for msg in rcpt_t.problems)


def test_unknown_zip_version_needed_returns_problem_receipt_without_raising(tmp_path: Path) -> None:
    """R8: an unknown zip version needed field gives a problem receipt in verify and replay."""
    fix = _build_fixture(tmp_path, subdir="bad_zip_ver")
    raw = bytearray(fix.bundle_path.read_bytes())
    pos_cd = raw.find(b"PK\x01\x02")
    assert pos_cd != -1
    # Byte offset +6 in the central directory header is version needed to extract (extract_version).
    # Standard library zipfile refuses extract_version > 63 with NotImplementedError.
    raw[pos_cd + 6] = 99
    bad_path = tmp_path / "unknown_version.firebundle"
    bad_path.write_bytes(bytes(raw))

    with pytest.raises(NotImplementedError):
        zipfile.ZipFile(bad_path, mode="r")

    expected_sha = _indep_sha256(bytes(raw))
    v_rcpt = verify_bundle(bad_path)
    r_rcpt = replay_bundle(bad_path)
    for rcpt in (v_rcpt, r_rcpt):
        assert rcpt.level is None
        assert rcpt.problems
        assert rcpt.bundle_sha256 == expected_sha
        assert rcpt.contract_digest is None
        assert rcpt.run_id is None
        assert rcpt.ledger_head is None
        assert rcpt.verdict is None
        assert rcpt.does_not_show == NOT_SHOWN


def test_single_byte_flips_in_zip_headers_never_raise(tmp_path: Path) -> None:
    """R8: flipping bytes in the central directory, EOCD, or header never raises."""
    fix = _build_fixture(tmp_path, subdir="byte_flip_sweep")
    raw = fix.bundle_path.read_bytes()
    sound_verify = verify_bundle(fix.bundle_path)
    sound_replay = replay_bundle(fix.bundle_path)
    assert sound_verify.level == Level.L1_INTACT
    assert sound_verify.problems == ()
    assert sound_replay.level == Level.L2_RECOMPUTED
    assert sound_replay.problems == ()

    eocd_pos = raw.rfind(b"PK\x05\x06")
    assert eocd_pos != -1
    cd_size, cd_offset, comment_len = struct.unpack_from("<IIH", raw, eocd_pos + 12)
    assert eocd_pos + 22 + comment_len == len(raw)
    assert raw[cd_offset : cd_offset + 4] == b"PK\x01\x02"

    positions = sorted(
        set(range(min(64, len(raw))))
        | set(range(cd_offset, cd_offset + cd_size))
        | set(range(eocd_pos, len(raw)))
    )
    mut_path = tmp_path / "flipped.firebundle"
    problem_count = 0
    for pos in positions:
        mutated = bytearray(raw)
        mutated[pos] ^= 0xFF
        mut_path.write_bytes(mutated)
        for rcpt in (verify_bundle(mut_path), replay_bundle(mut_path)):
            if rcpt.problems:
                problem_count += 1
            else:
                assert rcpt.contract_digest == sound_verify.contract_digest
                assert rcpt.run_id == sound_verify.run_id
                assert rcpt.ledger_head == sound_verify.ledger_head
    assert problem_count > 0


def test_replay_truth_omitted_detects_tampered_claim_record_and_look_digests(
    tmp_path: Path,
) -> None:
    """R8: truth-omitted bundle checks ledger before receipt and blocks tampered report."""
    fix = _build_fixture(tmp_path, with_truth=True, include_truth=False, subdir="omit_v16")
    base_members = _read_zip_members(fix.bundle_path)
    ws_dir = tmp_path / "report_ws"
    ws_dir.mkdir()
    sess = steps.Session(workspace=open_workspace(ws_dir), policy=default_policy())

    unchanged = ws_dir / "unchanged.firebundle"
    unchanged.write_bytes(fix.bundle_path.read_bytes())
    rcpt_ok = replay_bundle(unchanged)
    assert rcpt_ok.level == Level.L1_INTACT
    assert rcpt_ok.problems == ()
    assert rcpt_ok.verdict == fix.claim.verdict
    assert len(rcpt_ok.notes) == 1
    assert steps.report(sess, "unchanged.firebundle", "ok.md").written == ("ok.md",)

    claim_verdict = fix.claim.model_copy(update={"verdict": Verdict.INFERIOR})
    assert fix.claim.effect is not None
    claim_effect = fix.claim.model_copy(update={"effect": fix.claim.effect + 0.5})
    altered_rec = fix.run_record.model_copy(update={"seed": 999})
    other_preds_buf = io.BytesIO()
    write_predictions(_make_preds(cand_bias=0.25, base_bias=1.0), other_preds_buf)

    cases: tuple[tuple[str, dict[str, bytes] | None, dict[str, Any] | None, str], ...] = (
        (
            "verdict",
            {"claims.json": _indep_json(claim_verdict.model_dump(mode="json")).encode("utf-8")},
            None,
            "ledger_excerpt.jsonl",
        ),
        (
            "effect",
            {"claims.json": _indep_json(claim_effect.model_dump(mode="json")).encode("utf-8")},
            None,
            "ledger_excerpt.jsonl",
        ),
        (
            "record",
            {"run_record.json": _indep_json(altered_rec.model_dump(mode="json")).encode("utf-8")},
            None,
            "run_record.json",
        ),
        (
            "predictions",
            {"predictions.parquet": other_preds_buf.getvalue()},
            None,
            "predictions.parquet",
        ),
        (
            "truth_digest",
            None,
            {"truth_digest": "f" * 64},
            "manifest.json",
        ),
    )
    for label, replacements, manifest_updates, expected_member in cases:
        rel_bundle = f"tampered_{label}.firebundle"
        rel_md = f"tampered_{label}.md"
        tampered = _write_rehashed_bundle(
            base_members,
            ws_dir / rel_bundle,
            replacements=replacements,
            manifest_updates=manifest_updates,
        )
        rcpt = replay_bundle(tampered)
        assert rcpt.level == Level.L1_INTACT
        assert rcpt.notes == ()
        assert any(expected_member in msg for msg in rcpt.problems), (label, rcpt.problems)
        with pytest.raises(ValueError):
            steps.report(sess, rel_bundle, rel_md)
        assert not (ws_dir / rel_md).exists()


def test_stage6c_not_shown_has_four_entries_on_every_receipt(tmp_path: Path) -> None:
    """R8: NOT_SHOWN has four entries including the v17 text and every receipt carries them."""
    expected_fourth = (
        "The checks, the label test and the ledger are the producer's own. "
        "No one else ran them or holds a copy."
    )
    assert len(NOT_SHOWN) == 4
    assert NOT_SHOWN[3] == expected_fourth

    fix_l2 = _build_fixture(tmp_path, subdir="ns_l2")
    fix_l1 = _build_fixture(tmp_path, with_truth=True, include_truth=False, subdir="ns_l1")
    not_a_zip = tmp_path / "corrupt.firebundle"
    not_a_zip.write_bytes(b"not a zip archive")

    base_members = _read_zip_members(fix_l2.bundle_path)
    tampered = _write_rehashed_bundle(
        base_members,
        tmp_path / "ns_tampered.firebundle",
        replacements={"run_record.json": b"not-json"},
    )

    receipts = (
        verify_bundle(fix_l2.bundle_path),
        replay_bundle(fix_l2.bundle_path),
        verify_bundle(fix_l1.bundle_path),
        replay_bundle(fix_l1.bundle_path),
        verify_bundle(not_a_zip),
        replay_bundle(not_a_zip),
        verify_bundle(tampered),
        replay_bundle(tampered),
    )
    for rcpt in receipts:
        assert rcpt.does_not_show == NOT_SHOWN
        assert len(rcpt.does_not_show) == 4
        assert expected_fourth in rcpt.does_not_show


def test_stage6c_bundle_with_claim_schema_v2_does_not_replay(tmp_path: Path) -> None:
    """R8: a bundle holding a claim of schema honua.fire.claim.v2 does not replay."""
    fix = _build_fixture(tmp_path, subdir="v2_replay_ws")
    base_members = _read_zip_members(fix.bundle_path)
    claim_doc = json.loads(base_members["claims.json"].decode("utf-8"))

    # Case 1: authentic v2 payload (schema v2 and no v17 fields)
    v2_legacy = {
        k: v
        for k, v in claim_doc.items()
        if k not in {"leave_one_out_low", "leave_one_out_high", "sign_flip_p", "sign_flip_exact"}
    }
    v2_legacy["schema_version"] = "honua.fire.claim.v2"
    bundle_legacy = _write_rehashed_bundle(
        base_members,
        tmp_path / "legacy_v2.firebundle",
        replacements={"claims.json": _indep_json(v2_legacy).encode("utf-8")},
    )
    assert verify_bundle(bundle_legacy).level == Level.L1_INTACT
    rcpt_legacy = replay_bundle(bundle_legacy)
    assert rcpt_legacy.level == Level.L1_INTACT
    assert rcpt_legacy.verdict is None
    assert any("claims.json" in msg for msg in rcpt_legacy.problems)
    assert rcpt_legacy.does_not_show == NOT_SHOWN

    # Case 2: schema v2 even if the four fields are present
    v2_with_fields = dict(claim_doc)
    v2_with_fields["schema_version"] = "honua.fire.claim.v2"
    bundle_v2_fields = _write_rehashed_bundle(
        base_members,
        tmp_path / "v2_with_fields.firebundle",
        replacements={"claims.json": _indep_json(v2_with_fields).encode("utf-8")},
    )
    rcpt_fields = replay_bundle(bundle_v2_fields)
    assert rcpt_fields.level == Level.L1_INTACT
    assert rcpt_fields.verdict is None
    assert any("claims.json" in msg for msg in rcpt_fields.problems)
    assert rcpt_fields.does_not_show == NOT_SHOWN


def test_verify_and_replay_bundle_handle_deep_json_nesting(tmp_path: Path) -> None:
    """R8: verify_bundle and replay_bundle report problems instead of RecursionError."""
    fix = _build_fixture(tmp_path, subdir="deep_json")
    base = _read_zip_members(fix.bundle_path)
    deep = ("[" * 100_000 + "]" * 100_000).encode("utf-8")

    p_manifest = _write_raw_zip(
        tmp_path / "deep_manifest.firebundle",
        [(k, deep if k == "manifest.json" else base[k]) for k in MEMBERS],
    )
    rcpt_m = verify_bundle(p_manifest)
    assert rcpt_m.level is None
    assert any("manifest.json" in msg for msg in rcpt_m.problems)

    p_results = _write_rehashed_bundle(
        base,
        tmp_path / "deep_results.firebundle",
        replacements={"results.json": deep},
    )
    assert verify_bundle(p_results).level == Level.L1_INTACT
    rcpt_r = replay_bundle(p_results)
    assert rcpt_r.level == Level.L1_INTACT
    assert any("results.json" in msg for msg in rcpt_r.problems)
