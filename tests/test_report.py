"""Tests for report generation and prose number checking (rule R13)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from prior_helper import example_policy, example_prior_work
from pydantic import ValidationError

from honua_fire.bundle import Level, Receipt, replay_bundle, verify_bundle
from honua_fire.claims import (
    CheckResult,
    CheckStatus,
    Claim,
    Exposure,
    Verdict,
    build_claim,
    format_number,
)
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
from honua_fire.demo import DEMO_CASES, write_demo
from honua_fire.enrolment import make_enrolment, write_enrolment
from honua_fire.policy import default_policy
from honua_fire.predictions import (
    make_predictions,
    make_truth,
    read_predictions,
    read_truth,
    write_predictions,
    write_truth,
)
from honua_fire.report import (
    IGNORED_AFTER,
    Finding,
    bundle_claim,
    check_numbers,
    render_report,
)
from honua_fire.run import Fold, InputUse, RunPlan, RunRecord
from honua_fire.stats import compare
from honua_fire.steps import (
    Session,
    bundle,
    canary,
    check_report,
    declare,
    evaluate,
    report,
)
from honua_fire.workspace import open_workspace

_AT = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_VALID = datetime(2026, 7, 1, 18, 0, tzinfo=UTC)
_ISSUED = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_DATA_FROM = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
_DATA_TO = datetime(2026, 7, 1, 6, 0, tzinfo=UTC)
_LABELS_UNTIL = datetime(2026, 6, 30, 0, 0, tzinfo=UTC)
_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.write_text(canonical_json(doc) + "\n", encoding="utf-8")


def _write_study_inputs(
    ws_dir: Path, verdict_kind: str, *, clusters: list[str] | None = None
) -> tuple[Contract, RunRecord, list[str], list[str], list[float], list[float]]:
    clusters = clusters or [f"fire:c{i:02d}" for i in range(6)]
    decision = (
        Decision(rule=Rule.EQUIVALENCE, equivalence_margin=0.5)
        if verdict_kind == "equiv"
        else Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.2)
    )
    min_clusters = 8 if verdict_kind == "insufficient" else 6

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
            if verdict_kind == "superior":
                cand_err, base_err = 0.1, 1.0 + 0.05 * i
            elif verdict_kind == "inferior":
                cand_err, base_err = 1.0 + 0.05 * i, 0.1
            elif verdict_kind == "equiv":
                cand_err, base_err = 0.5, 0.5 + (0.02 if i % 2 == 0 else -0.02)
            else:
                cand_err, base_err = 0.5, 0.5 + (0.6 if i % 2 == 0 else -0.5)
            cand_preds.append(t_val + cand_err)
            base_preds.append(t_val + base_err)

    enrolment = make_enrolment(
        {
            "unit_id": unit_ids,
            "cluster_id": cluster_ids,
            "valid_at": [_VALID] * len(unit_ids),
            "decide_by": [_ISSUED] * len(unit_ids),
        }
    )
    write_enrolment(enrolment, ws_dir / "enrolment.parquet")

    contract = Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id=f"c_{verdict_kind}",
        study_id="study_report",
        question=f"Does cand beat base on 10-hour fuel moisture ({verdict_kind})?",
        unit=Entity(namespace="u", description="station hour"),
        cluster=Entity(namespace="fire", description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=decision,
        inference=Inference(
            alpha=0.05, family_size=1, min_clusters=min_clusters, null_shape=Shape.NORMAL
        ),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=enrolment.digest(),
        ),
        status=Status.CONFIRMATORY,
    )
    _write_json(ws_dir / "contract.json", contract.model_dump(mode="json"))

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
        run_id="run_main",
    )
    write_predictions(preds, ws_dir / "preds.parquet")
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    write_truth(truth, ws_dir / "truth.parquet")

    fitted = verdict_kind != "no_truth"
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
        run_id="run_main",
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
        seed=42,
        device="cpu",
        synthetic=False,
        cost=None,
    )
    _write_json(ws_dir / "record.json", record.model_dump(mode="json"))
    return contract, record, unit_ids, cluster_ids, cand_preds, base_preds


def _build_study_bundle(
    ws_dir: Path,
    *,
    verdict_kind: str,
    include_truth: bool = True,
    clusters: list[str] | None = None,
) -> tuple[Path, Claim, Receipt]:
    """Build a study on disk, run evaluate+bundle+replay, and return (path, claim, receipt)."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws = open_workspace(ws_dir)
    policy = example_policy()
    if verdict_kind == "invalid":
        policy = policy.model_copy(update={"licences_allowed": ("mit",)})
    session = Session(workspace=ws, policy=policy)
    _, record, unit_ids, cluster_ids, cand_preds, base_preds = _write_study_inputs(
        ws_dir, verdict_kind, clusters=clusters
    )

    declare(session, "contract.json", at=_AT)
    reruns: list[tuple[str, str]] = []
    if record.fitted:
        canary_out = canary(session, "record.json", "truth.parquet", "canaries")
        control_rec = record.model_copy(update={"run_id": "run_ctrl"})
        control_preds = make_predictions(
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
            run_id="run_ctrl",
        )
        _write_json(ws_dir / "ctrl_rec.json", control_rec.model_dump(mode="json"))
        write_predictions(control_preds, ws_dir / "ctrl_preds.parquet")
        reruns.append(("ctrl_rec.json", "ctrl_preds.parquet"))

        for idx, rel_truth in enumerate(canary_out.written):
            from honua_fire.predictions import read_truth

            c_truth = read_truth(ws_dir / rel_truth)
            rid = f"run_canary_{idx}"
            c_rec = record.model_copy(
                update={"run_id": rid, "label_version": c_truth.label_version}
            )
            c_preds = make_predictions(
                {
                    "unit_id": unit_ids + unit_ids,
                    "cluster_id": cluster_ids + cluster_ids,
                    "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
                    "valid_at": [_VALID] * (2 * len(unit_ids)),
                    "issued_at": [_ISSUED] * (2 * len(unit_ids)),
                    "prediction": cand_preds + base_preds,
                },
                units="pct",
                synthetic=True,
                run_id=rid,
            )
            _write_json(ws_dir / f"{rid}_rec.json", c_rec.model_dump(mode="json"))
            write_predictions(c_preds, ws_dir / f"{rid}_preds.parquet")
            reruns.append((f"{rid}_rec.json", f"{rid}_preds.parquet"))

    truth_arg = None if verdict_kind == "no_truth" else "truth.parquet"
    eval_out = evaluate(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=truth_arg,
        reruns=reruns,
        at=_AT,
    )
    assert eval_out.claim is not None
    bundle_name = "out.firebundle"
    bundle(
        session,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth=truth_arg,
        reruns=reruns,
        out=bundle_name,
        include_truth=include_truth,
    )
    bundle_path = ws_dir / bundle_name
    receipt = replay_bundle(bundle_path)
    return bundle_path, eval_out.claim, receipt


def _make_sample_claim(
    *,
    question: str = "Does model beat base on 10-hour moisture?",
    effect: float = 0.42,
    low: float = 0.15,
    high: float = 0.69,
    worst: float = -0.35,
    bar: float = 0.1,
    alpha: float = 0.05,
    n_clusters: int = 12,
    wins: int = 9,
    losses: int = 2,
    ties: int = 1,
    units: str = "pct",
    candidate: str = "cand_v1",
    baseline: str = "base_v1",
    contract_id: str = "ctr_01",
    study_id: str = "std_01",
    run_id: str = "run_01",
    check_reason: str = "",
) -> Claim:
    """Build a valid Claim with controlled numeric fields for check_numbers tests."""
    clusters = [f"fire:c{i:02d}" for i in range(n_clusters)]
    contract = Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id=contract_id,
        study_id=study_id,
        question=question,
        unit=Entity(namespace="u", description="unit"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate=candidate, baseline=baseline),
        metric=MetricSpec(name=Metric.MAE, units=units),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=bar),
        inference=Inference(alpha=alpha, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=_HEX_C,
        ),
        status=Status.CONFIRMATORY,
    )
    unit_ids = [f"u:{i}" for i in range(n_clusters)]
    truth_vals = [10.0] * n_clusters
    # Construct cluster differences with varying values so the interval has width
    cand_preds = [10.0] * n_clusters
    base_preds = [10.5 + 0.05 * i for i in range(n_clusters)]
    preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": clusters + clusters,
            "arm": [candidate] * n_clusters + [baseline] * n_clusters,
            "valid_at": [_VALID] * (2 * n_clusters),
            "issued_at": [_ISSUED] * (2 * n_clusters),
            "prediction": cand_preds + base_preds,
        },
        units=units,
        synthetic=False,
        run_id=run_id,
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": clusters, "truth": truth_vals},
        units=units,
        synthetic=False,
        label_version="v1",
    )
    comp = compare(contract, preds, truth)
    checks = (
        CheckResult(check="fit.model", status=CheckStatus.PASS, reason=check_reason),
        CheckResult(check="fit.licence", status=CheckStatus.PASS),
        CheckResult(check="time.asof", status=CheckStatus.PASS),
        CheckResult(check="time.per_unit", status=CheckStatus.PASS),
        CheckResult(check="split.clusters_disjoint", status=CheckStatus.PASS),
        CheckResult(check="split.label_canary", status=CheckStatus.PASS),
        CheckResult(check="inputs.present", status=CheckStatus.PASS),
        CheckResult(check="population.complete", status=CheckStatus.PASS),
        CheckResult(check="design.error_rate", status=CheckStatus.PASS),
        CheckResult(check="ledger.recorded", status=CheckStatus.PASS),
    )
    base_claim = build_claim(
        contract, checks, comp, Exposure(declared_before_look=True), run_id=run_id
    )
    return base_claim.model_copy(
        update={
            "effect": effect,
            "interval_low": low,
            "interval_high": high,
            "worst_difference": worst,
            "n_clusters": n_clusters,
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
    )


def test_finding_validation_and_immutability() -> None:
    """R13: Finding enforces strict positive lines, non-empty spaceless text, and immutability."""
    f = Finding(line=1, text="3.14")
    assert f.line == 1
    assert f.text == "3.14"
    with pytest.raises(ValidationError):
        Finding(line=0, text="3.14")
    with pytest.raises(ValidationError):
        Finding(line=-2, text="3.14")
    with pytest.raises(ValidationError):
        Finding(line=1, text="")
    with pytest.raises(ValidationError):
        Finding(line=1, text="3 14")
    with pytest.raises(ValidationError):
        Finding.model_validate({"line": True, "text": "1"})
    with pytest.raises(ValidationError):
        Finding.model_validate({"line": "1", "text": "1"})
    with pytest.raises(ValidationError):
        Finding.model_validate({"line": 1, "text": "1", "extra": 2})


def test_bundle_claim_right_bytes_and_refusals(tmp_path: Path) -> None:
    """R13: bundle_claim extracts the stored Claim only when bytes match a clean receipt."""
    b_path, expected_claim, receipt = _build_study_bundle(tmp_path / "ws1", verdict_kind="superior")
    raw = b_path.read_bytes()

    # Right bytes with replay receipt (L2) and verify receipt (L1)
    assert bundle_claim(raw, receipt) == expected_claim
    v_receipt = verify_bundle(b_path)
    assert v_receipt.level == Level.L1_INTACT
    assert bundle_claim(raw, v_receipt) == expected_claim

    # Right bytes with L1 replay receipt (truth omitted)
    b_l1, claim_l1, rec_l1 = _build_study_bundle(
        tmp_path / "ws_l1", verdict_kind="superior", include_truth=False
    )
    assert rec_l1.level == Level.L1_INTACT
    assert bundle_claim(b_l1.read_bytes(), rec_l1) == claim_l1

    # Other bytes (flipped byte, empty bytes, different bundle)
    flipped = bytes([raw[0] ^ 0xFF]) + raw[1:]
    with pytest.raises(ValueError, match="sha256"):
        bundle_claim(flipped, receipt)
    with pytest.raises(ValueError, match="sha256"):
        bundle_claim(b"", receipt)
    with pytest.raises(ValueError, match="sha256"):
        bundle_claim(b_l1.read_bytes(), receipt)

    # Receipt with a problem (even when sha256 matches and level is set)
    bad_prob = receipt.model_copy(update={"problems": ("results.json: mismatch",)})
    with pytest.raises(ValueError, match="problems"):
        bundle_claim(raw, bad_prob)

    # Receipt with level=None (even when problems is empty and sha256 matches)
    no_level = receipt.model_copy(update={"level": None})
    with pytest.raises(ValueError, match="level"):
        bundle_claim(raw, no_level)

    # Non-zip bytes matching a forged receipt
    junk = b"not a zip file"
    forged_rec = receipt.model_copy(update={"bundle_sha256": sha256_hex(junk)})
    with pytest.raises(ValueError):
        bundle_claim(junk, forged_rec)

    # Zip without claims.json matching a forged receipt
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("other.txt", "hello")
    no_claims_zip = buf.getvalue()
    with pytest.raises(ValueError):
        bundle_claim(
            no_claims_zip, receipt.model_copy(update={"bundle_sha256": sha256_hex(no_claims_zip)})
        )

    # Zip with invalid claims.json matching a forged receipt
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as zf:
        zf.writestr("claims.json", '{"bad": true}')
    bad_claims_zip = buf2.getvalue()
    with pytest.raises(ValueError):
        bundle_claim(
            bad_claims_zip,
            receipt.model_copy(update={"bundle_sha256": sha256_hex(bad_claims_zip)}),
        )

    # Wrong argument kinds
    for bad_data in ("bytes", bytearray(raw), b_path, None, 123):
        with pytest.raises(ValueError):
            bundle_claim(bad_data, receipt)  # type: ignore[arg-type]
    for bad_rec in (None, {}, "receipt", 42):
        with pytest.raises(ValueError):
            bundle_claim(raw, bad_rec)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "expected_verdict"),
    [
        ("superior", Verdict.SUPERIOR),
        ("inferior", Verdict.INFERIOR),
        ("equiv", Verdict.PRACTICALLY_EQUIVALENT),
        ("inconclusive", Verdict.INCONCLUSIVE),
        ("invalid", Verdict.INVALID_EVALUATION),
        ("insufficient", Verdict.INSUFFICIENT_EVIDENCE),
        ("no_truth", Verdict.FORECAST_NO_TRUTH),
    ],
)
def test_render_report_all_verdicts_and_both_levels(
    tmp_path: Path, kind: str, expected_verdict: Verdict
) -> None:
    """R13: render_report satisfies all five properties for every evaluate verdict at L1 and L2."""
    b_l2, claim_l2, rec_l2 = _build_study_bundle(tmp_path / f"ws_{kind}_l2", verdict_kind=kind)
    assert claim_l2.verdict == expected_verdict
    assert rec_l2.level == Level.L2_RECOMPUTED

    if kind == "no_truth":
        claim_l1 = claim_l2
        rec_l1 = rec_l2.model_copy(
            update={"level": Level.L1_INTACT, "notes": ("truth was not observed yet.",)}
        )
    else:
        _, claim_l1, rec_l1 = _build_study_bundle(
            tmp_path / f"ws_{kind}_l1", verdict_kind=kind, include_truth=False
        )
        assert rec_l1.level == Level.L1_INTACT

    for level, claim, receipt in (
        (Level.L2_RECOMPUTED, claim_l2, rec_l2),
        (Level.L1_INTACT, claim_l1, rec_l1),
    ):
        text = render_report(claim, receipt)
        # Property 5: deterministic
        assert render_report(claim, receipt) == text
        # Property 1: first line and single trailing newline
        assert text.split("\n")[0] == f"# {claim.study_id}: {claim.contract_id}"
        assert text.endswith("\n")
        assert not text.endswith("\n\n")
        # Property 2: required content
        assert claim.question in text
        assert claim.wording in text
        assert f"Verdict: {claim.verdict.value}" in text
        for chk in claim.checks:
            assert chk.check in text
            assert chk.status.value in text
            if chk.reason:
                assert chk.reason in text
        for item in claim.does_not_show:
            assert item in text
        for item in receipt.does_not_show:
            assert item in text
        for note in receipt.notes:
            assert note in text
        assert level.value in text
        assert claim.contract_digest in text
        assert receipt.bundle_sha256 in text
        assert receipt.ledger_head is not None
        assert receipt.ledger_head in text
        # Property 3: L1 warning
        l1_line = "The results in this bundle were not recomputed."
        if level == Level.L1_INTACT:
            assert l1_line in text
        else:
            assert l1_line not in text
        # Property 4: passes its own checker
        assert check_numbers(text, [claim]) == ()


def test_render_report_refusals(tmp_path: Path) -> None:
    """R13: render_report refuses wrong kinds, receipt problems, missing fields, or mismatches."""
    b_path, claim, receipt = _build_study_bundle(tmp_path / "ws", verdict_kind="superior")

    for bad_claim in (None, "claim", {}, 1):
        with pytest.raises(ValueError):
            render_report(bad_claim, receipt)  # type: ignore[arg-type]
    for bad_receipt in (None, "receipt", {}, 1):
        with pytest.raises(ValueError):
            render_report(claim, bad_receipt)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="problems"):
        render_report(claim, receipt.model_copy(update={"problems": ("broken",)}))
    with pytest.raises(ValueError, match="level"):
        render_report(claim, receipt.model_copy(update={"level": None}))
    with pytest.raises(ValueError, match="ledger_head"):
        render_report(claim, receipt.model_copy(update={"ledger_head": None}))
    with pytest.raises(ValueError, match="contract_digest"):
        render_report(claim, receipt.model_copy(update={"contract_digest": _HEX_C}))
    with pytest.raises(ValueError, match="run_id"):
        render_report(claim, receipt.model_copy(update={"run_id": "other_run"}))
    with pytest.raises(ValueError, match="verdict"):
        render_report(claim, receipt.model_copy(update={"verdict": Verdict.INFERIOR}))
    # verify_bundle receipt has verdict=None, so render_report must refuse it
    v_receipt = verify_bundle(b_path)
    assert v_receipt.verdict is None
    with pytest.raises(ValueError, match="verdict"):
        render_report(claim, v_receipt)


def test_check_numbers_input_refusals() -> None:
    """R13: check_numbers refuses non-string text and non-sequence or non-Claim claims."""
    claim = _make_sample_claim()
    for bad_text in (b"123", None, 42, ["123"]):
        with pytest.raises(ValueError):
            check_numbers(bad_text, [claim])  # type: ignore[arg-type]
    for bad_claims in (claim, "claims", {claim}, (c for c in [claim]), None, [claim, "bad"]):
        with pytest.raises(ValueError):
            check_numbers("value 1", bad_claims)  # type: ignore[arg-type]


def test_check_numbers_step1_dates_and_timestamps() -> None:
    """R13: check_numbers removes ISO dates and timestamps while flagging partial numbers."""
    passed = (
        "Observed on 2024-07-01, forecast at 2024-07-01T12:30Z, "
        "detail 2024-07-01T12:30:45.123456+00:00 and 2024-07-01T08:00:00-07:00 "
        "plus naive 2024-07-01T12:00:00."
    )
    assert check_numbers(passed, ()) == ()

    findings = check_numbers(
        "Year 2024 only.\nPartial 2024-07 date.\nClock 12:30 time.\nShort 07-01 day.",
        (),
    )
    assert findings == (
        Finding(line=1, text="2024"),
        Finding(line=2, text="2024"),
        Finding(line=2, text="07"),
        Finding(line=3, text="12"),
        Finding(line=3, text="30"),
        Finding(line=4, text="07"),
        Finding(line=4, text="01"),
    )


def test_check_numbers_step2_tokens_and_normalization() -> None:
    """R13: check_numbers ignores word-embedded numbers and versions and normalizes matches."""
    ignored = "Released under Apache-2.0, model v2, fire10, SHA-256, semver 1.2.3."
    assert check_numbers(ignored, ()) == ()
    # Digit before hyphen (cc0-1.0) is not [A-Za-z]- so 1.0 matches the exact pattern
    assert check_numbers("License cc0-1.0", ()) == (Finding(line=1, text="1.0"),)

    text = (
        "Count 39 fires, gain 2.5x, share 42 %, drop \u22120.75, "
        "scale 1,234.5, sci 3.5e-2, plus +7."
    )
    assert check_numbers(text, ()) == (
        Finding(line=1, text="39"),
        Finding(line=1, text="2.5x"),
        Finding(line=1, text="42%"),
        Finding(line=1, text="-0.75"),
        Finding(line=1, text="1,234.5"),
        Finding(line=1, text="3.5e-2"),
        Finding(line=1, text="+7"),
    )


def test_check_numbers_step3_backed_word_for_word() -> None:
    """R13: check_numbers backs exact tokens from every permitted Claim text field independently."""
    base = _make_sample_claim(
        question="Does 10-hour moisture improve on 2024-07-01?",
        units="g/m3 77",
        candidate="cand 88",
        baseline="base 99",
        contract_id="ctr 111",
        study_id="std 222",
        run_id="run 333",
        check_reason="checked 444 stations",
    )
    # Isolate wording/reasons/does_not_show so each token comes from exactly one Claim field
    claim = base.model_copy(
        update={
            "reasons": ("gap 555 recorded",),
            "does_not_show": ("limit 666 applies",),
            "wording": "SUPERIOR: note 777",
        }
    )
    backed_prose = "Tokens 10 77 88 99 111 222 333 444 555 666 777."
    assert check_numbers(backed_prose, [claim]) == ()

    # Date 2024-07-01 inside question does NOT back bare 2024; nearby unbacked tokens are findings
    unbacked = check_numbers("Year 2024, wrong 11, wrong 445, wrong 778.", [claim])
    assert unbacked == (
        Finding(line=1, text="2024"),
        Finding(line=1, text="11"),
        Finding(line=1, text="445"),
        Finding(line=1, text="778"),
    )


def test_check_numbers_step4_lists_headings_and_ignored_after() -> None:
    """R13: check_numbers skips list markers, heading numbers, and digits after IGNORED_AFTER."""
    assert IGNORED_AFTER == (
        "figure",
        "rule",
        "section",
        "stage",
        "step",
        "table",
        "version",
    )
    passed_lines = [
        "1. First item",
        "  2) Second item",
        "# 3. Heading",
        "## 4) Subheading",
        "5.",
        "### 6)",
        "See figure 1 and FIGURE 2 and Figure 3.",
        "Under rule 4 and RULE 5.",
        "In section 6 and Section 7.",
        "At stage 8 and STAGE 9.",
        "In (step 10) and Step 11.",
        "From table 12 and TABLE 13.",
        "For version 14 and Version 15.",
    ]
    assert check_numbers("\n".join(passed_lines), ()) == ()

    # Every word of IGNORED_AFTER with a decimal, sign, %, comma, x, or exponent is a finding
    finding_lines = [
        "figure 1.5",
        "rule 2.0",
        "section 3.1",
        "stage 4.2",
        "step 5.5",
        "table 6.0",
        "version 7.1",
        "step +1",
        "rule -2",
        "table 5%",
        "stage 2x",
        "figure 1,000",
        "section 1e2",
        "subsection 3",
        "section: 4",
        "midline 1. item",
        "1.5 item",
        "-1. item",
        "1.nospace",
    ]
    got = check_numbers("\n".join(finding_lines), ())
    expected = (
        Finding(line=1, text="1.5"),
        Finding(line=2, text="2.0"),
        Finding(line=3, text="3.1"),
        Finding(line=4, text="4.2"),
        Finding(line=5, text="5.5"),
        Finding(line=6, text="6.0"),
        Finding(line=7, text="7.1"),
        Finding(line=8, text="+1"),
        Finding(line=9, text="-2"),
        Finding(line=10, text="5%"),
        Finding(line=11, text="2x"),
        Finding(line=12, text="1,000"),
        Finding(line=13, text="1e2"),
        Finding(line=14, text="3"),
        Finding(line=15, text="4"),
        Finding(line=16, text="1"),
        Finding(line=17, text="1.5"),
        Finding(line=18, text="-1"),
        Finding(line=19, text="1"),
    )
    assert got == expected


def test_check_numbers_step5_values_signs_percent_exponents_and_nonfinite() -> None:
    """R13: check_numbers checks precision, signs, percent, commas, exponents, and overflow."""
    base = _make_sample_claim(
        question="plain question",
        effect=0.425,
        low=0.15,
        high=1234.0,
        worst=-0.35,
        bar=0.27,
        alpha=0.04,  # level = 0.96, 1 - level = 0.04
        n_clusters=17,
        wins=11,
        losses=4,
        ties=2,
        units="u",
        candidate="cand",
        baseline="base",
        contract_id="ctr",
        study_id="std",
        run_id="run",
    )
    # Clear all text-field numbers so every value must be backed strictly by step 5
    claim = base.model_copy(
        update={"wording": "SUPERIOR: plain", "reasons": ("plain",), "does_not_show": ("plain",)}
    )
    # Every one of the 12 numeric fields is distinct and tested:
    # effect=0.425 (exact half-unit boundary for 0.42!), low=0.15, high=1234.0, worst=-0.35,
    # bar=0.27, level=0.96, 1-level=0.04, n_clusters=17, min_clusters=6, wins=11, losses=4, ties=2
    backed = (
        "effect 0.42 +0.42 42.5% 4.25e-1; level 96% 0.96 0.96%; alpha 4% 0.04 4e-2; "
        "high 1,234; worst -0.35 \u22120.35 0.35 -35% 35%; "
        "counts 17 17% 6 11 4 2; low 0.15; bar 0.27."
    )
    assert check_numbers(backed, [claim]) == ()

    # Findings: wrong sign, out-of-precision, non-finite float, and non-finite half-unit
    unbacked_lines = [
        "Wrong sign on negative: +0.35 and +35%",
        "Wrong sign on positive: -0.42",
        "Precision miss: 0.41 and 4.27e-1 and 95%",
        "Thousands miss: 1,235",
        "Overflow float and half: 1e309 and 0e309 and 1e999999999999 and 0e999999999999",
        "Underflow non-zero miss: 1e-500",
    ]
    got = check_numbers("\n".join(unbacked_lines), [claim])
    assert got == (
        Finding(line=1, text="+0.35"),
        Finding(line=1, text="+35%"),
        Finding(line=2, text="-0.42"),
        Finding(line=3, text="0.41"),
        Finding(line=3, text="4.27e-1"),
        Finding(line=3, text="95%"),
        Finding(line=4, text="1,235"),
        Finding(line=5, text="1e309"),
        Finding(line=5, text="0e309"),
        Finding(line=5, text="1e999999999999"),
        Finding(line=5, text="0e999999999999"),
        Finding(line=6, text="1e-500"),
    )


def test_check_numbers_detects_single_changed_digit_in_report(tmp_path: Path) -> None:
    """R13: Changing a single digit in a rendered report is flagged by check_numbers."""
    _, claim, receipt = _build_study_bundle(tmp_path / "ws", verdict_kind="superior")
    report_text = render_report(claim, receipt)
    assert check_numbers(report_text, [claim]) == ()

    # Mutate the percentage level "95%" in the wording to "96%"
    assert "95%" in report_text
    mutated = report_text.replace("95%", "96%", 1)
    expected_line = next(
        idx for idx, line in enumerate(mutated.split("\n"), start=1) if "96%" in line
    )
    findings = check_numbers(mutated, [claim])
    assert findings == (Finding(line=expected_line, text="96%"),)


def test_check_numbers_multiple_claims_and_order() -> None:
    """R13: check_numbers combines backing across claims and reports findings in text order."""
    c1 = _make_sample_claim(effect=0.42, low=0.15, high=0.69, n_clusters=12)
    c2 = _make_sample_claim(effect=0.81, low=0.55, high=1.05, n_clusters=14)
    text = "First has 0.42 and 0.81.\nSecond has 0.99 then 17.\nThird has 88.5%."
    # With only c1, 0.81 is a finding too
    assert check_numbers(text, [c1]) == (
        Finding(line=1, text="0.81"),
        Finding(line=2, text="0.99"),
        Finding(line=2, text="17"),
        Finding(line=3, text="88.5%"),
    )
    # With both c1 and c2, 0.81 is backed; remaining findings keep line and column order
    assert check_numbers(text, (c1, c2)) == (
        Finding(line=2, text="0.99"),
        Finding(line=2, text="17"),
        Finding(line=3, text="88.5%"),
    )


def test_check_numbers_bar_zero_does_not_back_nonfinite_half() -> None:
    """R13: Even when a claim contains zero, a number with non-finite half-unit is never backed."""
    claim = _make_sample_claim(bar=0.0, ties=0)
    assert check_numbers("Zero 0 and 0.0 are backed.", [claim]) == ()
    assert check_numbers("Overflow half 0e309 and 0e500.", [claim]) == (
        Finding(line=1, text="0e309"),
        Finding(line=1, text="0e500"),
    )


def test_check_numbers_crlf_and_hash_sha256_independence() -> None:
    """R13: check_numbers splits strictly on LF and does not crash on CRLF or hex hashes."""
    digest = hashlib.sha256(b"demo").hexdigest()
    text = f"1. First\r\nDigest {digest}\r\nBad 77\r\n"
    assert check_numbers(text, ()) == (Finding(line=3, text="77"),)
    # Verify JSON round-trip of Finding
    f = Finding(line=3, text="77")
    assert Finding.model_validate_json(json.dumps(f.model_dump(mode="json"))) == f


def test_render_report_shows_wins_losses_ties_and_worst_cluster_when_present(
    tmp_path: Path,
) -> None:
    """R13: render_report prints wins, losses, ties, and worst cluster when the claim has them."""
    _, claim_sup, receipt_sup = _build_study_bundle(tmp_path / "ws_sup", verdict_kind="superior")
    text_sup = render_report(claim_sup, receipt_sup)
    assert claim_sup.wins is not None
    assert claim_sup.losses is not None
    assert claim_sup.ties is not None
    assert claim_sup.worst_cluster is not None
    assert claim_sup.worst_difference is not None
    expected_wlt = f"{claim_sup.wins} wins, {claim_sup.losses} losses, {claim_sup.ties} ties"
    assert expected_wlt in text_sup
    assert claim_sup.worst_cluster in text_sup
    assert format_number(claim_sup.worst_difference) in text_sup
    assert check_numbers(text_sup, [claim_sup]) == ()

    # Refused / no-truth verdict has None for wins/losses/ties/worst_cluster and omits them
    _, claim_nt, receipt_nt = _build_study_bundle(tmp_path / "ws_nt", verdict_kind="no_truth")
    assert claim_nt.wins is None and claim_nt.worst_cluster is None
    text_nt = render_report(claim_nt, receipt_nt)
    assert "wins," not in text_nt
    assert "Worst cluster:" not in text_nt
    assert check_numbers(text_nt, [claim_nt]) == ()


def test_check_numbers_huge_negative_exponent_and_exact_half_unit_boundary() -> None:
    """R13: check_numbers backs huge negative exponents only at 0 and enforces half-unit edge."""
    # Extreme negative exponent (>10 digits below zero): backed iff claim has exact 0.0
    claim_nonzero = _make_sample_claim(
        effect=1e-300, low=1e-300, high=0.5, worst=1e-300, bar=0.1, ties=1, losses=1, wins=4
    ).model_copy(
        update={"wording": "SUPERIOR: plain", "reasons": ("plain",), "does_not_show": ("plain",)}
    )
    assert check_numbers("Tiny 1e-99999999999 here.", [claim_nonzero]) == (
        Finding(line=1, text="1e-99999999999"),
    )

    claim_with_zero = _make_sample_claim(
        effect=0.4, low=0.2, high=0.6, worst=0.1, bar=0.0, ties=0, losses=0, wins=6
    ).model_copy(
        update={"wording": "SUPERIOR: plain", "reasons": ("plain",), "does_not_show": ("plain",)}
    )
    assert check_numbers("Tiny 1e-99999999999 here.", [claim_with_zero]) == ()

    # Exact half-unit of last digit: value=0.505 -> 0.50 is exactly 0.005 away (backed),
    # while value=0.5050001 -> 0.50 is just beyond half * (1 + 1e-9) (finding).
    claim_exact = _make_sample_claim(
        effect=0.505, low=0.2, high=0.8, worst=0.1, bar=0.1, ties=0, losses=0, wins=6
    ).model_copy(
        update={"wording": "SUPERIOR: plain", "reasons": ("plain",), "does_not_show": ("plain",)}
    )
    assert check_numbers("Exact half 0.50 and +0.50.", [claim_exact]) == ()

    claim_beyond = _make_sample_claim(
        effect=0.5050001, low=0.2, high=0.8, worst=0.1, bar=0.1, ties=0, losses=0, wins=6
    ).model_copy(
        update={"wording": "SUPERIOR: plain", "reasons": ("plain",), "does_not_show": ("plain",)}
    )
    assert check_numbers("Just beyond 0.50 and +0.50.", [claim_beyond]) == (
        Finding(line=1, text="0.50"),
        Finding(line=1, text="+0.50"),
    )


def test_check_numbers_worst_cluster_id_with_number_is_backed(tmp_path: Path) -> None:
    """R13: a report whose worst_cluster id contains a number yields no check_numbers finding."""
    numeric_clusters = [f"fire:{847 + i}" for i in range(6)]
    _, claim, receipt = _build_study_bundle(
        tmp_path / "ws_num_cluster", verdict_kind="superior", clusters=numeric_clusters
    )
    assert claim.worst_cluster == "fire:847"
    report_text = render_report(claim, receipt)
    assert "fire:847" in report_text
    assert check_numbers(report_text, [claim]) == ()
    assert check_numbers("Worst episode was 847.", [claim]) == ()
    assert check_numbers("Unrelated episode 848.", [claim]) == (Finding(line=1, text="848"),)


def test_check_numbers_leading_dot_short_units_and_demo_reports(tmp_path: Path) -> None:
    """R13: leading-dot and short-unit numbers match; digests/ids do not; demo reports pass."""
    found = check_numbers("Measured .987, -.25, 99ms, 3km, and 12.5K.", ())
    assert found == (
        Finding(line=1, text=".987"),
        Finding(line=1, text="-.25"),
        Finding(line=1, text="99"),
        Finding(line=1, text="3"),
        Finding(line=1, text="12.5"),
    )

    ignored = "Ignored tokens: 4ce1ba8c71a0, v1.987, hrrr_f01, 7abcd, 5ab1, and 5ab_."
    assert check_numbers(ignored, ()) == ()
    assert check_numbers("Three letters match: 5abc.", ()) == (Finding(line=1, text="5"),)

    claim = _make_sample_claim(effect=0.987, worst=-0.25).model_copy(
        update={"wording": "SUPERIOR: plain", "reasons": ("plain",), "does_not_show": ("plain",)}
    )
    assert check_numbers("Backed .987 and -.25.", [claim]) == ()
    assert check_numbers("Wrong sign +.25.", [claim]) == (Finding(line=1, text="+.25"),)

    reruns = (
        ("rerun_control.json", "rerun_control.parquet"),
        ("rerun_mirror.json", "rerun_mirror.parquet"),
        ("rerun_draw.json", "rerun_draw.parquet"),
    )
    for case in DEMO_CASES:
        ws_dir = tmp_path / f"demo_{case}"
        ws_dir.mkdir()
        ws = open_workspace(ws_dir)
        write_demo(ws, case)
        sess = Session(workspace=ws, policy=default_policy())
        declare(sess, "contract.json", at=_AT)
        evaluate(
            sess,
            "contract.json",
            "record.json",
            "predictions.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=reruns,
            at=_AT,
        )
        bundle(
            sess,
            "contract.json",
            "record.json",
            "predictions.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=reruns,
            out="study.firebundle",
        )
        report(sess, "study.firebundle", "report.md")
        chk = check_report(sess, "report.md", ("study.firebundle",))
        assert chk.findings == ()


def test_stage6c_report_prints_loo_and_sign_flip_and_passes_check_numbers(tmp_path: Path) -> None:
    """R13: render_report prints LOO range and sign-flip p-value and passes check_numbers."""
    # Exact sign-flip (n_clusters = 6 <= 20)
    _, claim_exact, receipt_exact = _build_study_bundle(
        tmp_path / "ws_exact", verdict_kind="superior"
    )
    assert claim_exact.leave_one_out_low is not None
    assert claim_exact.leave_one_out_high is not None
    assert claim_exact.sign_flip_p is not None
    assert claim_exact.sign_flip_exact is True
    text_exact = render_report(claim_exact, receipt_exact)
    lo_exact = format_number(claim_exact.leave_one_out_low)
    hi_exact = format_number(claim_exact.leave_one_out_high)
    p_exact = f"{claim_exact.sign_flip_p:.4g}"
    lines_exact = text_exact.split("\n")
    assert any("left out" in line and lo_exact in line and hi_exact in line for line in lines_exact)
    assert any(
        "sign-flip" in line and "exact" in line and "Monte Carlo" not in line and p_exact in line
        for line in lines_exact
    )
    assert check_numbers(text_exact, [claim_exact]) == ()

    # Monte Carlo sign-flip (n_clusters = 21 > 20)
    mc_clusters = [f"fire:mc{i:02d}" for i in range(21)]
    _, claim_mc, receipt_mc = _build_study_bundle(
        tmp_path / "ws_mc", verdict_kind="superior", clusters=mc_clusters
    )
    assert claim_mc.leave_one_out_low is not None
    assert claim_mc.leave_one_out_high is not None
    assert claim_mc.sign_flip_p is not None
    assert claim_mc.sign_flip_exact is False
    text_mc = render_report(claim_mc, receipt_mc)
    lo_mc = format_number(claim_mc.leave_one_out_low)
    hi_mc = format_number(claim_mc.leave_one_out_high)
    p_mc = f"{claim_mc.sign_flip_p:.4g}"
    lines_mc = text_mc.split("\n")
    assert any("left out" in line and lo_mc in line and hi_mc in line for line in lines_mc)
    assert any(
        "sign-flip" in line and "Monte Carlo" in line and "exact" not in line and p_mc in line
        for line in lines_mc
    )
    assert check_numbers(text_mc, [claim_mc]) == ()

    # Refused verdicts carry None and omit the LOO and sign-flip sentences
    for kind in ("invalid", "no_truth"):
        _, claim_ref, receipt_ref = _build_study_bundle(tmp_path / f"ws_{kind}", verdict_kind=kind)
        assert claim_ref.leave_one_out_low is None
        assert claim_ref.leave_one_out_high is None
        assert claim_ref.sign_flip_p is None
        assert claim_ref.sign_flip_exact is None
        text_ref = render_report(claim_ref, receipt_ref)
        assert "left out" not in text_ref
        assert "sign-flip" not in text_ref
        assert check_numbers(text_ref, [claim_ref]) == ()


def test_stage6c_check_numbers_backs_loo_and_sign_flip_to_printed_precision() -> None:
    """R13: prose quoting LOO range or sign-flip p to precision is backed; off is a finding."""
    claim = _make_sample_claim(
        effect=2.5,
        low=1.5,
        high=3.5,
        worst=-1.2,
        bar=0.5,
        alpha=0.05,
        n_clusters=12,
        wins=9,
        losses=2,
        ties=1,
    ).model_copy(
        update={
            "leave_one_out_low": 0.184,
            "leave_one_out_high": 0.637,
            "sign_flip_p": 0.03125,
            "sign_flip_exact": True,
            "wording": "SUPERIOR: plain",
            "reasons": ("plain",),
            "does_not_show": ("plain",),
        }
    )
    backed = (
        "With each cluster left out, effect ranges from +0.184 to +0.637 (0.18 to 0.64).\n"
        "The two-sided sign-flip p-value is 0.03125 (0.031, 3.125%)."
    )
    assert check_numbers(backed, [claim]) == ()

    off = "Off leave-one-out range: +0.186 to +0.632.\nOff sign-flip values: 0.033 and 0.0314."
    assert check_numbers(off, [claim]) == (
        Finding(line=1, text="+0.186"),
        Finding(line=1, text="+0.632"),
        Finding(line=2, text="0.033"),
        Finding(line=2, text="0.0314"),
    )

    # When the three fields are None (refused claim), none of those values are backed
    refused_like = claim.model_copy(
        update={
            "leave_one_out_low": None,
            "leave_one_out_high": None,
            "sign_flip_p": None,
            "sign_flip_exact": None,
        }
    )
    assert check_numbers("LOO +0.184 to +0.637, p = 0.03125.", [refused_like]) == (
        Finding(line=1, text="+0.184"),
        Finding(line=1, text="+0.637"),
        Finding(line=1, text="0.03125"),
    )


def test_report_prints_shared_label_pass_sentence(tmp_path: Path) -> None:
    """R13: report of a study with a shared-label PASS prints the exact sentence."""
    ws_dir = tmp_path / "ws_shared"
    ws_dir.mkdir(parents=True, exist_ok=True)
    contract, record, _, _, _, _ = _write_study_inputs(ws_dir, "superior")
    shared_label = record.folds[0].scored[0].split(":", 1)[1]
    shared_record = record.model_copy(
        update={
            "folds": (
                Fold(
                    scored=record.folds[0].scored,
                    fitted_on=(f"fire_fit:{shared_label}",),
                    labels_until=record.folds[0].labels_until,
                ),
            )
        }
    )
    _write_json(ws_dir / "record.json", shared_record.model_dump(mode="json"))
    sess = Session(workspace=open_workspace(ws_dir), policy=example_policy())
    declare(sess, "contract.json", at=_AT)
    c_out = canary(sess, "record.json", "truth.parquet", "canaries")
    base_preds = read_predictions(ws_dir / "preds.parquet")
    reruns: list[tuple[str, str]] = []
    for rid, lv in [
        ("ctrl", "lbl_v1"),
        *[
            (f"ans_{i}", read_truth(ws_dir / p).label_version)
            for i, p in enumerate(c_out.written)
        ],
    ]:
        r_rec = shared_record.model_copy(update={"run_id": rid, "label_version": lv})
        cols = {name: base_preds.table[name].to_pylist() for name in base_preds.table.column_names}
        r_preds = make_predictions(cols, units=base_preds.units, synthetic=False, run_id=rid)
        _write_json(ws_dir / f"{rid}.json", r_rec.model_dump(mode="json"))
        write_predictions(r_preds, ws_dir / f"{rid}.parquet")
        reruns.append((f"{rid}.json", f"{rid}.parquet"))

    ev = evaluate(
        sess,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns,
        at=_AT,
    )
    assert ev.claim is not None
    expected = (
        f"Fitted and scored clusters share 1 label(s) under different namespaces: {shared_label}. "
        "The fit and the scored data cover the same periods or groups; "
        "the check does not show they are independent."
    )
    disjoint = next(c for c in ev.claim.checks if c.check == "split.clusters_disjoint")
    assert disjoint.status == CheckStatus.PASS and disjoint.reason == expected
    bundle(
        sess,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns,
        out="study.firebundle",
    )
    report(sess, "study.firebundle", "report.md")
    text = (ws_dir / "report.md").read_text(encoding="utf-8")
    assert expected in text
    assert check_numbers(text, [ev.claim]) == ()


def test_check_numbers_v38_emphasis_units_hyphen_decimal_and_underscores() -> None:
    """R13: check_numbers flags v38 patterns while keeping identifiers and dates clean."""
    prose = (
        "Emphasis _0.4242_, __99.9__, *0.5*, units 77percent, 0.777points, "
        "77pct, RMSE-0.777, grouped 1_000."
    )
    assert check_numbers(prose, ()) == (
        Finding(line=1, text="0.4242"),
        Finding(line=1, text="99.9"),
        Finding(line=1, text="0.5"),
        Finding(line=1, text="77"),
        Finding(line=1, text="0.777"),
        Finding(line=1, text="77"),
        Finding(line=1, text="0.777"),
        Finding(line=1, text="1_000"),
    )
    clean = "run_12 sun_vs_blind_2 gem15 v1.1 10-h f042 2026-12-19 2026-12-19T10:00:00Z"
    assert check_numbers(clean, ()) == ()
    claim = _make_sample_claim(effect=1000.0)
    assert check_numbers("Total 1_000 fires.", [claim]) == ()


def test_check_numbers_v39_licence_names_clean_and_other_hyphen_decimals_flagged() -> None:
    """R13: all 12 licence prefixes ignore decimals; non-licence hyphen-decimals stay findings."""
    licences = (
        "Apache-2.0 CC-BY-4.0 CC-BY-SA-4.0 CC-BY-NC-4.0 cc-by-nc-nd-4.0 "
        "GPL-3.0 LGPL-3.0 AGPL-3.0 MPL-2.0 EPL-2.0 CeCILL-2.1 BSD-3.0"
    )
    assert check_numbers(licences, ()) == ()
    flagged = "RMSE-0.777 fooapache-2.0 nearby-1.0"
    assert check_numbers(flagged, ()) == (
        Finding(line=1, text="0.777"),
        Finding(line=1, text="2.0"),
        Finding(line=1, text="1.0"),
    )
