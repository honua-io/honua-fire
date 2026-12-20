"""Model Context Protocol server over steps.py plus propose, sources, and studies (rule R12)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from honua_fire import steps
from honua_fire.candidates import (
    StudyIndex,
    load_candidates,
    load_studies,
    propose,
    studies_digest,
)
from honua_fire.cli import open_session
from honua_fire.contract import canonical_json
from honua_fire.report import Finding
from honua_fire.sources import load_source_cards
from honua_fire.telemetry import append_attempt, attempt_of

__all__ = ["TOOLS", "EXTRA_TOOLS", "build_server", "main"]

TOOLS = (
    "declare", "check_fit", "check_run", "canary", "evaluate",
    "bundle", "replay", "report", "check_report",
)

EXTRA_TOOLS = ("propose", "sources", "studies")

_INSTRUCTIONS = (
    "Propose candidate questions first (sources and studies, then propose) and declare only "
    "the question the owner picks. "
    "Follow the six steps in order: "
    "declare, check-fit (check_fit), run (check_run and canary), "
    "evaluate, bundle (and replay), report (and check_report)."
)

_DESCRIPTIONS: dict[str, str] = {
    "declare": "Record a frozen study contract in the workspace ledger before any look.",
    "check_fit": "Check model fit and licences for a run plan against shipped cards.",
    "check_run": "Run the eight truth-free checks on a run record, predictions, and enrolment.",
    "canary": "Write changed-label truth files for the fold label-canary leakage test.",
    "evaluate": "Run all checks, record a look, compute the claim, and record the result.",
    "bundle": "Package an evaluated run, its inputs, and its ledger into a .firebundle archive.",
    "replay": "Replay a .firebundle archive and check whether its ledger head is recorded.",
    "report": "Replay a .firebundle archive and write its Markdown report in the workspace.",
    "check_report": "Check numbers in a prose file against the claims of one or more bundles.",
    "propose": "Check candidate questions against the register and source cards and record them.",
    "sources": "List the packaged data source cards sorted by id.",
    "studies": "List the past studies already run in this project and their index digest.",
}


def _now(clock: Callable[[], datetime] | None) -> datetime:
    return datetime.now(UTC) if clock is None else clock()


def _reruns_arg(reruns: Sequence[Sequence[str]]) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for item in reruns:
        if len(item) != 2:
            raise steps.StepError("each rerun must be a (record, predictions) pair")
        pairs.append((item[0], item[1]))
    return tuple(pairs)


def _record(
    session: steps.Session, started: datetime, finished: datetime, step: str,
    outcome: steps.Outcome | None, refusal: BaseException | None,
) -> None:
    attempt = attempt_of(
        at=started, surface="mcp", step=step,
        seconds=max(0.0, (finished - started).total_seconds()), outcome=outcome, refusal=refusal,
    )
    try:
        append_attempt(session.workspace, attempt)
    except OSError:
        pass


def _run_call(
    session: steps.Session, clock: Callable[[], datetime] | None, step: str,
    call: Callable[[datetime], tuple[dict[str, Any], steps.Outcome]],
) -> dict[str, Any]:
    started = _now(clock)
    try:
        payload, outcome = call(started)
    except (ValueError, OSError) as exc:
        _record(session, started, _now(clock), step, None, exc)
        err = {"error": type(exc).__name__, "message": str(exc)}
        raise ToolError(canonical_json(err)) from exc
    _record(session, started, _now(clock), step, outcome, None)
    return payload


def _run_step(
    session: steps.Session, clock: Callable[[], datetime] | None, step: str,
    call: Callable[[datetime], steps.Outcome],
) -> dict[str, Any]:
    def _wrap(at: datetime) -> tuple[dict[str, Any], steps.Outcome]:
        outcome = call(at)
        return outcome.model_dump(mode="json"), outcome

    return _run_call(session, clock, step, _wrap)


def _load_policy_studies(session: steps.Session) -> StudyIndex | None:
    if session.policy.studies_file is None:
        return None
    return load_studies(Path(session.policy.studies_file))


def _run_propose(session: steps.Session, candidates: str) -> tuple[dict[str, Any], steps.Outcome]:
    reg = None if session.policy.register_dir is None else Path(session.policy.register_dir)
    studies = _load_policy_studies(session)
    payload, findings = propose(session.workspace, candidates, reg, load_source_cards(), studies)
    rep: tuple[Finding, ...] = ()
    if findings:
        cs = load_candidates(session.workspace.resolve(candidates))
        pos = {c.id: i for i, c in enumerate(cs.candidates, 1)}
        rep = tuple(
            Finding(line=1 if f.candidate == "*" else pos[f.candidate],
                    text=f"{f.code}:{f.candidate}")
            for f in findings
        )
    return payload, steps.Outcome(step="propose", findings=rep)


def _run_studies(session: steps.Session) -> tuple[dict[str, Any], steps.Outcome]:
    idx = _load_policy_studies(session)
    payload: dict[str, Any] = {
        "step": "studies",
        "digest": None if idx is None else studies_digest(idx),
        "studies": [] if idx is None else [s.model_dump(mode="json") for s in idx.studies],
    }
    return payload, steps.Outcome(step="studies")


def _run_sources(session: steps.Session) -> tuple[dict[str, Any], steps.Outcome]:
    cards, allowed = load_source_cards(), set(session.policy.licences_allowed)
    sources = [
        {**cards[k].model_dump(mode="json"), "allowed": cards[k].licence in allowed}
        for k in sorted(cards)
    ]
    return {"step": "sources", "sources": sources}, steps.Outcome(step="sources")


def _make_extra_tools(
    session: steps.Session, clock: Callable[[], datetime] | None
) -> dict[str, Callable[..., dict[str, Any]]]:
    def _propose(candidates: str) -> dict[str, Any]:
        return _run_call(session, clock, "propose", lambda _at: _run_propose(session, candidates))
    def _sources() -> dict[str, Any]:
        return _run_call(session, clock, "sources", lambda _at: _run_sources(session))
    def _studies() -> dict[str, Any]:
        return _run_call(session, clock, "studies", lambda _at: _run_studies(session))
    return {"propose": _propose, "sources": _sources, "studies": _studies}


def _make_tools(
    session: steps.Session,
    clock: Callable[[], datetime] | None,
) -> dict[str, Callable[..., dict[str, Any]]]:
    def _declare(contract: str) -> dict[str, Any]:
        return _run_step(
            session, clock, "declare", lambda at: steps.declare(session, contract, at=at)
        )

    def _check_fit(contract: str, plan: str) -> dict[str, Any]:
        return _run_step(
            session, clock, "check_fit", lambda _at: steps.check_fit(session, contract, plan)
        )

    def _check_run(contract: str, record: str, predictions: str, enrolment: str) -> dict[str, Any]:
        return _run_step(
            session, clock, "check_run",
            lambda _at: steps.check_run(
                session, contract, record, predictions, enrolment=enrolment
            ),
        )

    def _canary(record: str, truth: str, out: str) -> dict[str, Any]:
        return _run_step(
            session, clock, "canary", lambda _at: steps.canary(session, record, truth, out)
        )

    def _evaluate(
        contract: str, record: str, predictions: str, enrolment: str,
        truth: str | None = None, reruns: tuple[list[str], ...] = (),
    ) -> dict[str, Any]:
        return _run_step(
            session, clock, "evaluate",
            lambda at: steps.evaluate(
                session, contract, record, predictions,
                enrolment=enrolment, truth=truth, reruns=_reruns_arg(reruns), at=at,
            ),
        )

    def _bundle(
        contract: str, record: str, predictions: str, enrolment: str, out: str,
        truth: str | None = None, reruns: tuple[list[str], ...] = (), include_truth: bool = True,
    ) -> dict[str, Any]:
        return _run_step(
            session, clock, "bundle",
            lambda _at: steps.bundle(
                session, contract, record, predictions, enrolment=enrolment,
                truth=truth, reruns=_reruns_arg(reruns), out=out, include_truth=include_truth,
            ),
        )

    def _replay(bundle: str) -> dict[str, Any]:
        return _run_step(session, clock, "replay", lambda _at: steps.replay(session, bundle))

    def _report(bundle: str, out: str) -> dict[str, Any]:
        return _run_step(session, clock, "report", lambda _at: steps.report(session, bundle, out))

    def _check_report(text: str, bundles: list[str]) -> dict[str, Any]:
        return _run_step(
            session, clock, "check_report",
            lambda _at: steps.check_report(session, text, tuple(bundles)),
        )

    return {
        "declare": _declare, "check_fit": _check_fit, "check_run": _check_run,
        "canary": _canary, "evaluate": _evaluate, "bundle": _bundle, "replay": _replay,
        "report": _report, "check_report": _check_report,
        **_make_extra_tools(session, clock),
    }


def build_server(
    session: steps.Session,
    *,
    clock: Callable[[], datetime] | None = None,
) -> MCPServer[Any]:
    """Build an MCPServer exposing the twelve tools for one fixed session."""
    if not isinstance(session, steps.Session):
        raise ValueError("session must be a Session")
    if clock is not None and not callable(clock):
        raise ValueError("clock must be callable or None")
    server: MCPServer[Any] = MCPServer(name="honua-fire", instructions=_INSTRUCTIONS)
    tools = _make_tools(session, clock)
    for name in (*TOOLS, *EXTRA_TOOLS):
        server.add_tool(
            tools[name],
            name=name,
            description=_DESCRIPTIONS[name],
            structured_output=True,
        )
    return server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="honua-fire-mcp", allow_abbrev=False)
    parser.add_argument("--workspace", default=".", metavar="DIR")
    parser.add_argument("--policy", default=None, metavar="FILE")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Start the honua-fire MCP server over stdio for one workspace and policy."""
    if argv is not None and (isinstance(argv, str | bytes) or not isinstance(argv, Sequence)):
        raise ValueError("argv must be a sequence of strings or None")
    args = _build_parser().parse_args(None if argv is None else list(argv))
    try:
        session = open_session(args.workspace, args.policy)
    except (ValueError, OSError) as exc:
        err = {"error": type(exc).__name__, "message": str(exc)}
        sys.stderr.write(f"{canonical_json(err)}\n")
        return 1
    build_server(session).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
