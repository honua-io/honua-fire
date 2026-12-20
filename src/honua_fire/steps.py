"""Agent-facing workflow steps composing the frozen core modules (rule R12)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from honua_fire.asof import check_asof
from honua_fire.bundle import (
    MAX_BUNDLE_BYTES,
    BundleError,
    Receipt,
    build_evidence,
    replay_bundle,
    write_bundle,
)
from honua_fire.claims import CheckResult, CheckStatus, Claim
from honua_fire.contract import Contract, TimingMode, load_contract
from honua_fire.design import check_design
from honua_fire.enrolment import Enrolment, check_population, check_unit_times, read_enrolment
from honua_fire.fit import check_fit as fit_check_fit
from honua_fire.fit import check_fit_record
from honua_fire.leakage import canary_tasks, check_clusters_disjoint, check_label_canary
from honua_fire.ledger import (
    contains_head,
    evidence_of,
    read_ledger,
    record_look,
    record_result,
)
from honua_fire.ledger import declare as ledger_declare
from honua_fire.modelcards import load_model_cards
from honua_fire.policy import Policy, check_spend
from honua_fire.predictions import (
    PredictionSet,
    TruthSet,
    read_predictions,
    read_truth,
    write_truth,
)
from honua_fire.priorwork import check_prior_work
from honua_fire.report import Finding, bundle_claim, check_numbers, render_report
from honua_fire.run import RunRecord, load_run_plan, load_run_record
from honua_fire.sources import check_inputs_present, load_source_cards
from honua_fire.workspace import Workspace

__all__ = [
    "StepError",
    "Session",
    "Outcome",
    "declare",
    "check_fit",
    "check_run",
    "canary",
    "evaluate",
    "bundle",
    "replay",
    "report",
    "check_report",
]


class StepError(ValueError):
    """Raised when a workflow step refuses its own arguments or preconditions."""


@dataclass(frozen=True)
class Session:
    """Workspace boundary and policy governing every step an agent may invoke."""

    workspace: Workspace
    policy: Policy

    def __post_init__(self) -> None:
        if not isinstance(self.workspace, Workspace):
            raise StepError("workspace must be a Workspace")
        if not isinstance(self.policy, Policy):
            raise StepError("policy must be a Policy")


class Outcome(BaseModel):
    """Structured result returned by every function in steps.py."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    step: str
    contract_digest: str | None = None
    checks: tuple[CheckResult, ...] = ()
    claim: Claim | None = None
    receipt: Receipt | None = None
    written: tuple[str, ...] = ()
    findings: tuple[Finding, ...] = ()
    in_ledger: bool | None = None
    bundle_levels: dict[str, str | None] = Field(default_factory=dict)


def _req_session(session: object) -> Session:
    if not isinstance(session, Session):
        raise StepError(f"session must be a Session, got {type(session).__name__}")
    return session


def _resolve_place(session: Session, place: object, label: str) -> Path:
    if not isinstance(place, str):
        raise StepError(f"{label} must be relative path text, got {type(place).__name__}")
    try:
        return session.workspace.resolve(place)
    except ValueError as exc:
        raise StepError(f"invalid {label} path {place!r}: {exc}") from exc


def _resolve_reruns(
    session: Session, reruns: Sequence[tuple[str, str]]
) -> tuple[tuple[Path, Path], ...]:
    if not isinstance(reruns, list | tuple):
        raise StepError("reruns must be a list or tuple of (record, predictions) pairs")
    resolved: list[tuple[Path, Path]] = []
    for item in reruns:
        if not isinstance(item, list | tuple) or len(item) != 2:
            raise StepError("each rerun must be a (record, predictions) pair")
        rec_path = _resolve_place(session, item[0], "rerun record")
        pred_path = _resolve_place(session, item[1], "rerun predictions")
        resolved.append((rec_path, pred_path))
    return tuple(resolved)


def _rel(session: Session, path: Path) -> str:
    return path.relative_to(session.workspace.root).as_posix()


def _check_not_protected(session: Session, resolved: Path) -> None:
    root = session.workspace.root
    protected = (session.workspace.ledger_path, root / "attempts.jsonl", root / "candidates.jsonl")
    if resolved in protected:
        raise StepError("cannot overwrite the workspace ledger, attempts, or candidates log")


def _check_new_target(session: Session, raw: str, resolved: Path, label: str) -> None:
    if resolved.exists() or resolved.is_symlink() or (session.workspace.root / raw).is_symlink():
        raise StepError(f"{label} already exists: {raw!r}")
    if not resolved.parent.is_dir():
        raise StepError(f"{label} parent folder does not exist: {raw!r}")


def _read_run_inputs(
    contract_path: Path,
    record_path: Path,
    preds_path: Path,
    enrolment_path: Path,
    truth_path: Path | None,
    rerun_paths: tuple[tuple[Path, Path], ...],
) -> tuple[
    Contract,
    RunRecord,
    PredictionSet,
    Enrolment,
    TruthSet | None,
    tuple[tuple[RunRecord, PredictionSet], ...],
]:
    contract_obj = load_contract(contract_path)
    record_obj = load_run_record(record_path)
    preds_obj = read_predictions(preds_path)
    if preds_obj.run_id != record_obj.run_id:
        raise StepError(
            f"predictions.run_id {preds_obj.run_id!r} differs from "
            f"record.run_id {record_obj.run_id!r}"
        )
    enrolment_obj = read_enrolment(enrolment_path)
    truth_obj = None if truth_path is None else read_truth(truth_path)
    rerun_objs = tuple((load_run_record(rp), read_predictions(pp)) for rp, pp in rerun_paths)
    return contract_obj, record_obj, preds_obj, enrolment_obj, truth_obj, rerun_objs


def _run_checks_without_canary(
    session: Session,
    contract_obj: Contract,
    record_obj: RunRecord,
    preds_obj: PredictionSet,
    enrolment_obj: Enrolment,
    truth_obj: TruthSet | None = None,
) -> tuple[CheckResult, ...]:
    cards, sources = load_model_cards(), load_source_cards()
    fit_model, fit_licence = check_fit_record(
        contract_obj, record_obj, preds_obj, cards, sources, session.policy.licences_allowed
    )
    return (
        fit_model,
        fit_licence,
        check_asof(contract_obj, preds_obj, record_obj, sources),
        check_unit_times(contract_obj, enrolment_obj, preds_obj),
        check_clusters_disjoint(contract_obj, record_obj, preds_obj),
        check_inputs_present(record_obj, preds_obj),
        check_population(contract_obj, enrolment_obj, preds_obj, truth_obj),
        check_design(contract_obj),
    )


def _all_run_checks(
    session: Session,
    contract_obj: Contract,
    record_obj: RunRecord,
    preds_obj: PredictionSet,
    enrolment_obj: Enrolment,
    truth_obj: TruthSet | None,
    rerun_objs: tuple[tuple[RunRecord, PredictionSet], ...],
) -> tuple[CheckResult, ...]:
    base = _run_checks_without_canary(
        session, contract_obj, record_obj, preds_obj, enrolment_obj, truth_obj
    )
    if truth_obj is not None:
        canary_check = check_label_canary(record_obj, preds_obj, truth_obj, rerun_objs)
    elif not record_obj.fitted:
        canary_check = CheckResult(
            check="split.label_canary",
            status=CheckStatus.NOT_APPLICABLE,
            reason="the run fitted nothing",
        )
    else:
        canary_check = CheckResult(
            check="split.label_canary",
            status=CheckStatus.NOT_RUN,
            reason="no truth was given",
        )
    return (*base[:5], canary_check, *base[5:])


def _read_bundle_claim(bundle_path: Path) -> tuple[Receipt, Claim]:
    st = bundle_path.stat()
    if st.st_size > MAX_BUNDLE_BYTES:
        raise BundleError(f"bundle size {st.st_size} exceeds MAX_BUNDLE_BYTES")
    with bundle_path.open("rb") as fh:
        raw = fh.read(MAX_BUNDLE_BYTES + 1)
    if len(raw) > MAX_BUNDLE_BYTES:
        raise BundleError("bundle size exceeds MAX_BUNDLE_BYTES")
    receipt = replay_bundle(bundle_path)
    claim = bundle_claim(raw, receipt)
    return receipt, claim


def declare(session: Session, contract: str, *, at: datetime) -> Outcome:
    """Step 1: declare a frozen contract in the workspace ledger."""
    sess = _req_session(session)
    contract_path = _resolve_place(sess, contract, "contract")
    contract_obj = load_contract(contract_path)
    if contract_obj.prior_work is not None:
        if sess.policy.register_dir is None:
            raise StepError("contract has prior_work but policy sets no register_dir")
        findings = check_prior_work(contract_obj.prior_work, Path(sess.policy.register_dir))
        if findings:
            detail = "; ".join(f"{item.code}: {item.message}" for item in findings)
            raise StepError(f"prior work check refused declaration: {detail}")
    ledger_declare(sess.workspace, contract_obj, at=at)
    return Outcome(step="declare", contract_digest=contract_obj.digest())


def check_fit(session: Session, contract: str, plan: str) -> Outcome:
    """Step 2: check model fit and licences for a planned run against shipped cards."""
    sess = _req_session(session)
    contract_path = _resolve_place(sess, contract, "contract")
    plan_path = _resolve_place(sess, plan, "plan")
    contract_obj = load_contract(contract_path)
    plan_obj = load_run_plan(plan_path)
    checks = fit_check_fit(
        contract_obj,
        plan_obj,
        load_model_cards(),
        load_source_cards(),
        sess.policy.licences_allowed,
    )
    return Outcome(step="check_fit", contract_digest=contract_obj.digest(), checks=checks)


def check_run(
    session: Session, contract: str, record: str, predictions: str, *, enrolment: str
) -> Outcome:
    """Step 3: run the eight checks that require no truth."""
    sess = _req_session(session)
    contract_path = _resolve_place(sess, contract, "contract")
    record_path = _resolve_place(sess, record, "record")
    preds_path = _resolve_place(sess, predictions, "predictions")
    enrolment_path = _resolve_place(sess, enrolment, "enrolment")
    contract_obj, record_obj, preds_obj, enrolment_obj, _, _ = _read_run_inputs(
        contract_path, record_path, preds_path, enrolment_path, None, ()
    )
    check_spend(record_obj.cost, sess.policy)
    checks = _run_checks_without_canary(sess, contract_obj, record_obj, preds_obj, enrolment_obj)
    return Outcome(step="check_run", contract_digest=contract_obj.digest(), checks=checks)


def canary(session: Session, record: str, truth: str, out: str) -> Outcome:
    """Step 3: write changed-label truth files for the label canary test."""
    sess = _req_session(session)
    record_path = _resolve_place(sess, record, "record")
    truth_path = _resolve_place(sess, truth, "truth")
    out_path = _resolve_place(sess, out, "out")
    _check_not_protected(sess, out_path)
    _check_new_target(sess, out, out_path, "out")
    record_obj = load_run_record(record_path)
    truth_obj = read_truth(truth_path)
    tasks = canary_tasks(record_obj, truth_obj)
    try:
        out_path.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise StepError(f"out already exists: {out!r}") from exc
    written: list[str] = []
    for task in tasks:
        dest = out_path / f"fold{task.fold:03d}_{task.kind}.parquet"
        write_truth(task.truth, dest)
        written.append(_rel(sess, dest))
    return Outcome(step="canary", written=tuple(written))


def evaluate(
    session: Session,
    contract: str,
    record: str,
    predictions: str,
    *,
    enrolment: str,
    truth: str | None,
    reruns: Sequence[tuple[str, str]] = (),
    at: datetime,
) -> Outcome:
    """Step 4: check, record look, build evidence, and record result in the ledger."""
    sess = _req_session(session)
    contract_path = _resolve_place(sess, contract, "contract")
    record_path = _resolve_place(sess, record, "record")
    preds_path = _resolve_place(sess, predictions, "predictions")
    enrolment_path = _resolve_place(sess, enrolment, "enrolment")
    truth_path = None if truth is None else _resolve_place(sess, truth, "truth")
    rerun_paths = _resolve_reruns(sess, reruns)

    contract_obj, record_obj, preds_obj, enrolment_obj, truth_obj, rerun_objs = _read_run_inputs(
        contract_path, record_path, preds_path, enrolment_path, truth_path, rerun_paths
    )
    check_spend(record_obj.cost, sess.policy)
    checks = _all_run_checks(
        sess, contract_obj, record_obj, preds_obj, enrolment_obj, truth_obj, rerun_objs
    )
    ev = evidence_of(preds_obj, truth_obj, record_obj, rerun_objs, sess.policy.licences_allowed)
    look = record_look(sess.workspace, contract_obj, ev, at=at)
    if truth_obj is None and contract_obj.timing.mode == TimingMode.HINDCAST:
        return Outcome(
            step="evaluate",
            contract_digest=contract_obj.digest(),
            checks=checks,
            claim=None,
            in_ledger=True,
        )
    entries = read_ledger(sess.workspace.ledger_path)
    _, claim = build_evidence(contract_obj, preds_obj, truth_obj, checks, entries, look)
    record_result(sess.workspace, claim, look, at=at)
    return Outcome(
        step="evaluate",
        contract_digest=contract_obj.digest(),
        checks=claim.checks,
        claim=claim,
    )


def bundle(
    session: Session,
    contract: str,
    record: str,
    predictions: str,
    *,
    enrolment: str,
    truth: str | None,
    reruns: Sequence[tuple[str, str]] = (),
    out: str,
    include_truth: bool = True,
) -> Outcome:
    """Step 5: package an evaluated run and its ledger into a .firebundle archive."""
    sess = _req_session(session)
    contract_path = _resolve_place(sess, contract, "contract")
    record_path = _resolve_place(sess, record, "record")
    preds_path = _resolve_place(sess, predictions, "predictions")
    enrolment_path = _resolve_place(sess, enrolment, "enrolment")
    truth_path = None if truth is None else _resolve_place(sess, truth, "truth")
    rerun_paths = _resolve_reruns(sess, reruns)
    out_path = _resolve_place(sess, out, "out")
    if (sess.workspace.root / out).is_symlink():
        raise BundleError(f"bundle path already exists: {out_path}")

    contract_obj, record_obj, preds_obj, enrolment_obj, truth_obj, rerun_objs = _read_run_inputs(
        contract_path, record_path, preds_path, enrolment_path, truth_path, rerun_paths
    )
    check_spend(record_obj.cost, sess.policy)
    checks = _all_run_checks(
        sess, contract_obj, record_obj, preds_obj, enrolment_obj, truth_obj, rerun_objs
    )
    ev = evidence_of(preds_obj, truth_obj, record_obj, rerun_objs, sess.policy.licences_allowed)
    ev_payload = ev.model_dump(mode="json")
    c_digest = contract_obj.digest()
    entries = read_ledger(sess.workspace.ledger_path)
    look = next(
        (
            entry
            for entry in entries
            if entry.kind == "look"
            and entry.contract_digest == c_digest
            and entry.payload == ev_payload
        ),
        None,
    )
    if look is None:
        raise StepError(
            f"no matching look in ledger for contract {c_digest[:12]} and run {record_obj.run_id}"
        )
    write_bundle(
        out_path,
        contract=contract_obj,
        predictions=preds_obj,
        truth=truth_obj,
        run_record=record_obj,
        checks=checks,
        entries=entries,
        look=look,
        include_truth=include_truth,
    )
    return Outcome(
        step="bundle",
        contract_digest=c_digest,
        written=(_rel(sess, out_path),),
    )


def replay(session: Session, bundle: str) -> Outcome:
    """Step 5: replay a bundle and check whether its ledger head is in this workspace."""
    sess = _req_session(session)
    bundle_path = _resolve_place(sess, bundle, "bundle")
    receipt = replay_bundle(bundle_path)
    if receipt.ledger_head is None:
        in_ledger: bool | None = None
    else:
        in_ledger = contains_head(read_ledger(sess.workspace.ledger_path), receipt.ledger_head)
    return Outcome(
        step="replay",
        contract_digest=receipt.contract_digest,
        receipt=receipt,
        in_ledger=in_ledger,
    )


def report(session: Session, bundle: str, out: str) -> Outcome:
    """Step 6: replay a bundle and write its deterministic Markdown report."""
    sess = _req_session(session)
    bundle_path = _resolve_place(sess, bundle, "bundle")
    out_path = _resolve_place(sess, out, "out")
    _check_not_protected(sess, out_path)
    if out_path.suffix != ".md":
        raise StepError(f"report output path must end in .md: {out!r}")
    _check_new_target(sess, out, out_path, "out")
    receipt, claim = _read_bundle_claim(bundle_path)
    text = render_report(claim, receipt)
    try:
        fh = out_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise StepError(f"out already exists: {out!r}") from exc
    with fh:
        fh.write(text)
    return Outcome(
        step="report",
        contract_digest=receipt.contract_digest,
        claim=claim,
        receipt=receipt,
        written=(_rel(sess, out_path),),
    )


def check_report(session: Session, text: str, bundles: Sequence[str]) -> Outcome:
    """Step 6: check a prose file's numbers against the claims of the supplied bundles."""
    sess = _req_session(session)
    text_path = _resolve_place(sess, text, "text")
    if not isinstance(bundles, list | tuple):
        raise StepError("bundles must be a list or tuple of relative path texts")
    bundle_paths = tuple(_resolve_place(sess, item, "bundle") for item in bundles)
    content = text_path.read_text(encoding="utf-8")
    loaded = tuple(_read_bundle_claim(bp) for bp in bundle_paths)
    claims = tuple(claim for _, claim in loaded)
    bundle_levels = {
        raw: (None if rcpt.level is None else rcpt.level.value)
        for raw, (rcpt, _) in zip(bundles, loaded, strict=True)
    }
    findings = check_numbers(content, claims)
    return Outcome(step="check_report", findings=findings, bundle_levels=bundle_levels)
