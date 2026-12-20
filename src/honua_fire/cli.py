"""Command-line shell over the nine workflow functions of steps.py (rule R12)."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from honua_fire import steps
from honua_fire.audit import (
    _parse_anchor,
    anchor_statement,
    check_anchor,
    register,
    render_register,
)
from honua_fire.candidates import (
    CANDIDATES_NAME,
    StudyIndex,
    load_candidates,
    load_studies,
    propose,
    studies_digest,
)
from honua_fire.claims import CheckStatus
from honua_fire.contract import canonical_json, sha256_hex
from honua_fire.demo import write_demo
from honua_fire.ledger import read_ledger
from honua_fire.policy import Policy, PolicyError, default_policy, load_policy
from honua_fire.report import Finding
from honua_fire.sources import load_source_cards
from honua_fire.telemetry import (
    ATTEMPTS_NAME,
    append_attempt,
    attempt_of,
    read_attempts,
    summarize,
)
from honua_fire.workspace import Workspace, open_workspace

__all__ = ["build_parser", "open_session", "main"]


def _add_run_positionals(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("contract", metavar="CONTRACT")
    sub.add_argument("record", metavar="RECORD")
    sub.add_argument("predictions", metavar="PREDICTIONS")
    sub.add_argument("--enrolment", required=True, metavar="FILE")


def _add_eval_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--truth", default=None, metavar="FILE")
    sub.add_argument(
        "--rerun", nargs=2, action="append", default=[], metavar=("RECORD", "PREDICTIONS")
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the honua-fire command line."""
    parser = argparse.ArgumentParser(prog="honua-fire", allow_abbrev=False)
    parser.add_argument("--workspace", default=".", metavar="DIR")
    parser.add_argument("--policy", default=None, metavar="FILE")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p_declare = subparsers.add_parser("declare", allow_abbrev=False)
    p_declare.add_argument("contract", metavar="CONTRACT")

    p_check_fit = subparsers.add_parser("check-fit", allow_abbrev=False)
    p_check_fit.add_argument("contract", metavar="CONTRACT")
    p_check_fit.add_argument("plan", metavar="PLAN")

    p_check_run = subparsers.add_parser("check-run", allow_abbrev=False)
    _add_run_positionals(p_check_run)

    p_canary = subparsers.add_parser("canary", allow_abbrev=False)
    p_canary.add_argument("record", metavar="RECORD")
    p_canary.add_argument("truth", metavar="TRUTH")
    p_canary.add_argument("out", metavar="OUT")

    p_evaluate = subparsers.add_parser("evaluate", allow_abbrev=False)
    _add_run_positionals(p_evaluate)
    _add_eval_options(p_evaluate)

    p_bundle = subparsers.add_parser("bundle", allow_abbrev=False)
    _add_run_positionals(p_bundle)
    _add_eval_options(p_bundle)
    p_bundle.add_argument("--out", required=True, metavar="FILE", help="FILE ending in .firebundle")
    p_bundle.add_argument("--without-truth", action="store_true", default=False)

    p_replay = subparsers.add_parser("replay", allow_abbrev=False)
    p_replay.add_argument("bundle", metavar="BUNDLE")

    p_report = subparsers.add_parser("report", allow_abbrev=False)
    p_report.add_argument("bundle", metavar="BUNDLE")
    p_report.add_argument("out", metavar="OUT")

    p_check_report = subparsers.add_parser("check-report", allow_abbrev=False)
    p_check_report.add_argument("text", metavar="TEXT")
    p_check_report.add_argument("bundles", nargs="*", metavar="BUNDLE")

    p_demo = subparsers.add_parser("demo", allow_abbrev=False)
    p_demo.add_argument("case", metavar="CASE")

    p_questions = subparsers.add_parser("questions", allow_abbrev=False)
    p_questions.add_argument("out", nargs="?", default=None, metavar="OUT")

    p_anchor = subparsers.add_parser("anchor", allow_abbrev=False)
    p_anchor.add_argument("out", metavar="OUT")

    p_check_anchor = subparsers.add_parser("check-anchor", allow_abbrev=False)
    p_check_anchor.add_argument("statement", metavar="STATEMENT")
    subparsers.add_parser("telemetry", allow_abbrev=False)
    p_propose = subparsers.add_parser("propose", allow_abbrev=False)
    p_propose.add_argument("candidates", metavar="CANDIDATES")
    subparsers.add_parser("sources", allow_abbrev=False)
    subparsers.add_parser("studies", allow_abbrev=False)

    return parser


def _policy_inside_workspace(policy_path: Path, workspace: Workspace) -> bool:
    root = workspace.root
    resolved = Path(os.path.realpath(policy_path, strict=False))
    if resolved.is_relative_to(root):
        return True
    parent_resolved = Path(os.path.realpath(policy_path.parent, strict=False))
    if policy_path.name and (parent_resolved / policy_path.name).is_relative_to(root):
        return True
    cur = (
        Path(policy_path.anchor)
        if policy_path.is_absolute()
        else Path(os.path.realpath(".", strict=False))
    )
    parts = policy_path.parts[1:] if policy_path.is_absolute() else policy_path.parts
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
            continue
        nxt = cur / part
        if nxt.is_symlink() and nxt.is_relative_to(root):
            return True
        cur = Path(os.path.realpath(nxt, strict=False)) if nxt.is_symlink() else nxt
    return False


def _load_session_policy(policy_arg: str | None, workspace: Workspace) -> Policy:
    if policy_arg is None:
        return default_policy()
    if not policy_arg.strip():
        raise ValueError("policy path must not be empty")
    policy_path = Path(policy_arg)
    if _policy_inside_workspace(policy_path, workspace):
        raise ValueError(f"policy file must lie outside workspace: {policy_arg!r}")
    return load_policy(policy_path)


def open_session(workspace: str, policy: str | None) -> steps.Session:
    """Open the workspace and policy as a Session, refusing in-workspace policies."""
    if not isinstance(workspace, str):
        raise ValueError("workspace must be text")
    if policy is not None and not isinstance(policy, str):
        raise ValueError("policy must be text or None")
    if not workspace.strip():
        raise ValueError("workspace path must not be empty")
    ws = open_workspace(Path(workspace))
    loaded_policy = _load_session_policy(policy, ws)
    for field_name in ("register_dir", "studies_file"):
        value = getattr(loaded_policy, field_name)
        if value is not None and _policy_inside_workspace(Path(value), ws):
            raise PolicyError(f"{field_name} must lie outside workspace: {value!r}")
    return steps.Session(workspace=ws, policy=loaded_policy)


def _now(clock: Callable[[], datetime] | None) -> datetime:
    if clock is None:
        return datetime.now(UTC)
    return clock()


def _reruns_arg(raw: list[list[str]]) -> tuple[tuple[str, str], ...]:
    return tuple((rec, pred) for rec, pred in raw)


def _refuse_attempts_out(workspace: Workspace, raw: str) -> None:
    if workspace.resolve(raw) in (workspace.root / ATTEMPTS_NAME, workspace.root / CANDIDATES_NAME):
        raise ValueError("cannot overwrite the workspace attempts or candidates log")


def _dispatch(
    session: steps.Session,
    args: argparse.Namespace,
    at: datetime,
) -> steps.Outcome:
    cmd: str = args.command
    if cmd == "declare":
        return steps.declare(session, args.contract, at=at)
    if cmd == "check-fit":
        return steps.check_fit(session, args.contract, args.plan)
    if cmd == "check-run":
        return steps.check_run(
            session, args.contract, args.record, args.predictions, enrolment=args.enrolment
        )
    if cmd == "canary":
        _refuse_attempts_out(session.workspace, args.out)
        return steps.canary(session, args.record, args.truth, args.out)
    if cmd == "evaluate":
        return steps.evaluate(
            session, args.contract, args.record, args.predictions,
            enrolment=args.enrolment, truth=args.truth, reruns=_reruns_arg(args.rerun), at=at,
        )
    if cmd == "bundle":
        return steps.bundle(
            session, args.contract, args.record, args.predictions,
            enrolment=args.enrolment, truth=args.truth, reruns=_reruns_arg(args.rerun),
            out=args.out, include_truth=not args.without_truth,
        )
    if cmd == "replay":
        return steps.replay(session, args.bundle)
    if cmd == "report":
        _refuse_attempts_out(session.workspace, args.out)
        return steps.report(session, args.bundle, args.out)
    if cmd == "check-report":
        return steps.check_report(session, args.text, tuple(args.bundles))
    raise ValueError(f"unknown command: {cmd!r}")


def _exit_code(outcome: steps.Outcome) -> int:
    has_fail = any(check.status.value == "FAIL" for check in outcome.checks)
    has_problems = outcome.receipt is not None and bool(outcome.receipt.problems)
    has_findings = bool(outcome.findings)
    return 3 if (has_fail or has_problems or has_findings) else 0


def _write_target(workspace: Workspace, raw: str, data: bytes, *, replace_anchor: bool) -> None:
    out_path = workspace.resolve(raw)
    protected = (workspace.ledger_path, workspace.root / ATTEMPTS_NAME,
                 workspace.root / CANDIDATES_NAME)
    if out_path in protected:
        raise ValueError("cannot overwrite the workspace ledger, attempts, or candidates log")
    if out_path.exists() or (workspace.root / raw).is_symlink():
        if not replace_anchor or not out_path.is_file():
            raise ValueError(f"output file already exists: {raw!r}")
        if _parse_anchor(out_path.read_bytes())[0] is None:
            raise ValueError(f"existing file is not an anchor statement: {raw!r}")
        out_path.write_bytes(data)
        return
    with out_path.open("xb") as fh:
        fh.write(data)


def _load_policy_studies(session: steps.Session) -> StudyIndex | None:
    if session.policy.studies_file is None:
        return None
    return load_studies(Path(session.policy.studies_file))


def _run_propose(session: steps.Session, raw: str) -> tuple[dict[str, object], int, steps.Outcome]:
    reg = None if session.policy.register_dir is None else Path(session.policy.register_dir)
    studies = _load_policy_studies(session)
    payload, findings = propose(session.workspace, raw, reg, load_source_cards(), studies)
    rep: tuple[Finding, ...] = ()
    if findings:
        cs = load_candidates(session.workspace.resolve(raw))
        pos = {c.id: i for i, c in enumerate(cs.candidates, 1)}
        rep = tuple(
            Finding(line=1 if f.candidate == "*" else pos[f.candidate],
                    text=f"{f.code}:{f.candidate}")
            for f in findings
        )
    out = steps.Outcome(step="propose", findings=rep)
    return payload, _exit_code(out), out


def _run_studies(session: steps.Session) -> tuple[dict[str, object], int, steps.Outcome]:
    idx = _load_policy_studies(session)
    payload: dict[str, object] = {
        "step": "studies",
        "digest": None if idx is None else studies_digest(idx),
        "studies": [] if idx is None else [s.model_dump(mode="json") for s in idx.studies],
    }
    return payload, 0, steps.Outcome(step="studies")


def _run_command(
    session: steps.Session, args: argparse.Namespace, started: datetime
) -> tuple[dict[str, object], int, steps.Outcome]:
    if args.command == "demo":
        written = write_demo(session.workspace, args.case)
        out = steps.Outcome(step="demo", written=tuple(written))
        return {"step": "demo", "written": list(written)}, 0, out
    if args.command in ("questions", "anchor", "check-anchor"):
        return _run_audit(session.workspace, args)
    if args.command == "propose":
        return _run_propose(session, args.candidates)
    if args.command == "sources":
        cards = load_source_cards()
        allowed = set(session.policy.licences_allowed)
        payload: dict[str, object] = {
            "step": "sources",
            "sources": [
                {**cards[k].model_dump(mode="json"), "allowed": cards[k].licence in allowed}
                for k in sorted(cards)
            ],
        }
        return payload, 0, steps.Outcome(step="sources")
    if args.command == "studies":
        return _run_studies(session)
    outcome = _dispatch(session, args, started)
    return outcome.model_dump(mode="json"), _exit_code(outcome), outcome


def _record(workspace: Workspace, started: datetime, finished: datetime, step: str,
            outcome: steps.Outcome | None, refusal: BaseException | None) -> None:
    attempt = attempt_of(
        at=started, surface="cli", step=step,
        seconds=max(0.0, (finished - started).total_seconds()), outcome=outcome, refusal=refusal,
    )
    try:
        append_attempt(workspace, attempt)
    except OSError:
        pass


def _run_audit(
    workspace: Workspace, args: argparse.Namespace
) -> tuple[dict[str, object], int, steps.Outcome]:
    entries = read_ledger(workspace.ledger_path)
    if args.command == "questions":
        qs = [item.model_dump(mode="json") for item in register(entries)]
        if args.out is not None:
            _write_target(
                workspace, args.out, render_register(entries).encode("utf-8"), replace_anchor=False
            )
        out = steps.Outcome(step="questions", written=(args.out,) if args.out is not None else ())
        return {"step": "questions", "questions": qs}, 0, out
    if args.command == "anchor":
        stmt = anchor_statement(entries)
        _write_target(workspace, args.out, stmt, replace_anchor=True)
        out = steps.Outcome(step="anchor", written=(args.out,))
        return {"step": "anchor", "written": [args.out], "sha256": sha256_hex(stmt)}, 0, out
    res = check_anchor(entries, workspace.resolve(args.statement).read_bytes())
    code = 0 if res.status == CheckStatus.PASS else 3
    out = steps.Outcome(step="check_anchor")
    return {"step": "check-anchor", "check": res.model_dump(mode="json")}, code, out


def _emit_err(exc: BaseException) -> int:
    sys.stderr.write(f"{canonical_json({'error': type(exc).__name__, 'message': str(exc)})}\n")
    return 1


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
) -> int:
    """Run one honua-fire workflow command, writing JSON to stdout or stderr."""
    if argv is not None and (isinstance(argv, str | bytes) or not isinstance(argv, Sequence)):
        raise ValueError("argv must be a sequence of strings or None")
    if clock is not None and not callable(clock):
        raise ValueError("clock must be callable or None")
    args = build_parser().parse_args(None if argv is None else list(argv))
    try:
        session = open_session(args.workspace, args.policy)
    except (ValueError, OSError) as exc:
        return _emit_err(exc)
    if args.command == "telemetry":
        try:
            payload: dict[str, object] = {
                "step": "telemetry", "summary": summarize(read_attempts(session.workspace))
            }
        except (ValueError, OSError) as exc:
            return _emit_err(exc)
        sys.stdout.write(f"{canonical_json(payload)}\n")
        return 0
    started, step = _now(clock), args.command.replace("-", "_")
    try:
        payload, code, outcome = _run_command(session, args, started)
    except (ValueError, OSError) as exc:
        _record(session.workspace, started, _now(clock), step, None, exc)
        return _emit_err(exc)
    _record(session.workspace, started, _now(clock), step, outcome, None)
    sys.stdout.write(f"{canonical_json(payload)}\n")
    return code
