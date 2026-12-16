"""Stored sessions that follow or break one rule and their replay runner (rule R12)."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, field_validator, model_validator

from honua_fire import steps
from honua_fire.claims import REQUIRED_CHECKS, CheckStatus, Stamp, Verdict
from honua_fire.contract import read_document
from honua_fire.demo import DEMO_CASES, DEMO_FILES, write_demo
from honua_fire.steps import Outcome, Session, StepError
from honua_fire.workspace import Workspace

__all__ = [
    "SCENARIO_SCHEMA",
    "Expect",
    "Step",
    "Scenario",
    "Observed",
    "Run",
    "load_scenarios",
    "run_scenario",
]

SCENARIO_SCHEMA = "honua.fire.scenario.v1"
_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")
_RULES = frozenset(f"R{i}" for i in range(1, 14))
_TOOLS = "declare check_fit check_run canary evaluate bundle replay report check_report".split()
_DEMO_SET, _CHECKS_SET = frozenset(DEMO_FILES), frozenset(REQUIRED_CHECKS)


class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)


class Expect(_StrictModel):
    error: str | None = None
    verdict: Verdict | None = None
    stamps: tuple[Stamp, ...] = ()
    failed_checks: tuple[str, ...] = ()
    problems: bool = False
    findings: bool = False

    @model_validator(mode="after")
    def _validate(self) -> Expect:
        if self.error is not None:
            others = (self.verdict, self.stamps, self.failed_checks, self.problems, self.findings)
            if not self.error.strip() or any(others):
                raise ValueError("error must be non-empty and not combined with other expectations")
        fc = self.failed_checks
        if any(c not in _CHECKS_SET for c in fc) or list(fc) != sorted(set(fc)):
            raise ValueError("failed_checks must contain unique sorted REQUIRED_CHECKS names")
        return self


class Step(_StrictModel):
    tool: str
    arguments: dict[str, JsonValue]
    expect: Expect

    @field_validator("tool")
    @classmethod
    def _check_tool(cls, value: str) -> str:
        if value not in _TOOLS:
            raise ValueError(f"unknown tool: {value!r}")
        return value


class Scenario(_StrictModel):
    schema_version: Literal["honua.fire.scenario.v1"]
    scenario_id: str
    title: str
    rule: str
    kind: Literal["follows", "breaks"]
    demo: str
    texts: dict[str, str]
    steps: tuple[Step, ...]

    @model_validator(mode="after")
    def _validate(self) -> Scenario:
        if not _ID_RE.fullmatch(self.scenario_id) or not self.title.strip():
            raise ValueError(f"invalid scenario_id or title: {self.scenario_id!r}")
        if self.rule not in _RULES or self.demo not in DEMO_CASES or not self.steps:
            raise ValueError("invalid rule, demo, or empty steps")
        if any(not n.endswith(".md") or n in _DEMO_SET for n in self.texts):
            raise ValueError("texts names must end in .md and not collide with DEMO_FILES")
        if self.kind == "follows" and any(_adverse(s.expect) for s in self.steps):
            raise ValueError("follows scenario cannot expect error, failure, problem, or finding")
        if self.kind == "breaks" and not any(_adverse(s.expect, soft=True) for s in self.steps):
            raise ValueError("breaks scenario must expect at least one refusal or adverse outcome")
        return self


class Observed(_StrictModel):
    tool: str
    seen: Expect
    as_expected: bool


class Run(_StrictModel):
    scenario_id: str
    kind: str
    passed: bool
    steps: tuple[Observed, ...]


def _adverse(ex: Expect, *, soft: bool = False) -> bool:
    hard = ex.error is not None or bool(ex.failed_checks) or ex.problems or ex.findings
    return hard or (
        soft and (ex.verdict == Verdict.INVALID_EVALUATION or Stamp.EXPLORATORY in ex.stamps)
    )


def _matches(exp: Expect, seen: Expect) -> bool:
    if exp.error is not None or seen.error is not None:
        return exp.error == seen.error
    return (
        (exp.verdict is None or seen.verdict == exp.verdict)
        and set(exp.stamps).issubset(seen.stamps)
        and seen.failed_checks == exp.failed_checks
        and seen.problems == exp.problems
        and seen.findings == exp.findings
    )


def _prepare_kwargs(tool: str, arguments: dict[str, JsonValue]) -> dict[str, Any]:
    params = inspect.signature(getattr(steps, tool)).parameters
    allowed = {n for n in params if n not in ("session", "at")}
    req = {n for n, p in params.items() if n in allowed and p.default is inspect.Parameter.empty}
    if set(arguments) - allowed or req - set(arguments):
        raise StepError(f"invalid arguments for {tool}: {sorted(arguments)}")
    kwargs: dict[str, Any] = dict(arguments)
    if "reruns" in kwargs:
        raw = kwargs["reruns"]
        if not isinstance(raw, list | tuple) or any(
            not isinstance(it, list | tuple) or len(it) != 2 for it in raw
        ):
            raise StepError("reruns must be a list of pairs")
        kwargs["reruns"] = [(it[0], it[1]) for it in raw]
    return kwargs


def _run_step(step: Step, session: Session, clock: Callable[[], datetime]) -> Observed:
    try:
        kwargs = _prepare_kwargs(step.tool, step.arguments)
        if step.tool in ("declare", "evaluate"):
            kwargs["at"] = clock()
        out: Outcome = getattr(steps, step.tool)(session, **kwargs)
        cl = out.claim
        seen = Expect(
            verdict=cl.verdict if cl else None,
            stamps=cl.stamps if cl else (),
            failed_checks=tuple(
                sorted(c.check for c in out.checks if c.status == CheckStatus.FAIL)
            ),
            problems=out.receipt is not None and bool(out.receipt.problems),
            findings=bool(out.findings),
        )
    except (ValueError, OSError) as exc:
        seen = Expect(error=type(exc).__name__)
    return Observed(tool=step.tool, seen=seen, as_expected=_matches(step.expect, seen))


def load_scenarios() -> tuple[Scenario, ...]:
    """Load all shipped JSON scenarios from data/scenarios, sorted by scenario_id."""
    folder = Path(__file__).resolve().parent / "data" / "scenarios"
    files = sorted(p for p in folder.glob("*.json") if p.is_file())
    items = [Scenario.model_validate_json(read_document(p)) for p in files]
    if len({s.scenario_id for s in items}) != len(items):
        raise ValueError("duplicate scenario_id in scenarios folder")
    return tuple(sorted(items, key=lambda s: s.scenario_id))


def run_scenario(scenario: Scenario, session: Session, *, clock: Callable[[], datetime]) -> Run:
    """Replay a Scenario in an empty workspace against steps.py using the given clock."""
    if not (isinstance(scenario, Scenario) and isinstance(session, Session) and callable(clock)):
        raise ValueError("invalid arguments for run_scenario")
    ws: Workspace = session.workspace
    if any(ws.root.iterdir()):
        raise ValueError("scenario workspace must be empty")
    targets = [(ws.resolve(name), text) for name, text in scenario.texts.items()]
    if len({p for p, _ in targets}) != len(targets) or any(
        not p.parent.is_dir() for p, _ in targets
    ):
        raise ValueError("invalid or duplicate target path in scenario texts")
    write_demo(ws, scenario.demo)
    for path, text in targets:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(text)
    obs = tuple(_run_step(step, session, clock) for step in scenario.steps)
    ok = all(item.as_expected for item in obs)
    return Run(scenario_id=scenario.scenario_id, kind=scenario.kind, passed=ok, steps=obs)
