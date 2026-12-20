"""Append-only attempts log for operator inspection (rule R12)."""
import os
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from honua_fire.contract import canonical_json
from honua_fire.steps import Outcome
from honua_fire.workspace import Workspace

__all__ = ["ATTEMPTS_NAME", "ATTEMPT_SCHEMA", "RESULTS", "Attempt",
           "attempt_of", "append_attempt", "read_attempts", "summarize"]
ATTEMPTS_NAME = "attempts.jsonl"
ATTEMPT_SCHEMA: Literal["honua.fire.attempt.v1"] = "honua.fire.attempt.v1"
RESULTS = ("ok", "flagged", "refused")
class Attempt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal["honua.fire.attempt.v1"]
    at: str
    surface: Literal["cli", "mcp"]
    step: str
    result: Literal["ok", "flagged", "refused"]
    error: str | None
    message: str | None
    seconds: float
    contract_digest: str | None
    verdict: str | None
    failed_checks: tuple[str, ...]
    findings: int
    receipt_level: str | None
    @model_validator(mode="after")
    def _check(self) -> Self:
        s, ref, m = self, self.result == "refused", self.message
        if len(s.at) != 27 or not s.step.strip() or s.seconds < 0 or s.findings < 0:
            raise ValueError("at must be UTC, step non-empty, seconds and findings >= 0")
        datetime.strptime(s.at, "%Y-%m-%dT%H:%M:%S.%fZ")
        if ref != (s.error is not None) or ref != (m is not None) or len(m or "") > 300:
            raise ValueError("error and message (<= 300 chars) must be set iff refused")
        return self
def attempt_of(*, at: datetime, surface: str, step: str, seconds: float,
               outcome: Outcome | None, refusal: BaseException | None) -> Attempt:
    if (outcome is None) == (refusal is None):
        raise ValueError("exactly one of outcome and refusal is required")
    if not isinstance(at, datetime) or at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("at must be a timezone-aware datetime")
    if surface not in ("cli", "mcp"):
        raise ValueError(f"surface must be 'cli' or 'mcp', got {surface!r}")
    ts = f"{(u := at.astimezone(UTC)).year:04d}-{u.strftime('%m-%dT%H:%M:%S.%fZ')}"
    if refusal is not None and isinstance(refusal, BaseException):
        kw: dict[str, Any] = dict(result="refused", error=type(refusal).__name__,
            message=str(refusal)[:300], contract_digest=None, verdict=None,
            failed_checks=(), findings=0, receipt_level=None)
    elif isinstance(outcome, Outcome):
        fc = tuple(c.check for c in outcome.checks if c.status.value == "FAIL")
        r, c = outcome.receipt, outcome.claim
        kw = dict(result="flagged" if (fc or (r and r.problems) or outcome.findings) else "ok",
            error=None, message=None, contract_digest=outcome.contract_digest, failed_checks=fc,
            verdict=c.verdict.value if c else None, findings=len(outcome.findings),
            receipt_level=r.level.value if r and r.level else None)
    else:
        raise ValueError("expected an Outcome or BaseException")
    return Attempt(schema_version=ATTEMPT_SCHEMA, at=ts,
        surface="cli" if surface == "cli" else "mcp", step=step, seconds=seconds, **kw)
def append_attempt(workspace: Workspace, attempt: Attempt) -> None:
    if not isinstance(workspace, Workspace) or not isinstance(attempt, Attempt):
        raise ValueError("expected a Workspace and an Attempt")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
    fd = os.open(workspace.root / ATTEMPTS_NAME, flags, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(canonical_json(attempt.model_dump(mode="json")) + "\n")
def read_attempts(workspace: Workspace) -> tuple[Attempt, ...]:
    if not isinstance(workspace, Workspace):
        raise ValueError("workspace must be a Workspace")
    try:
        lines = (workspace.root / ATTEMPTS_NAME).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ()
    out: list[Attempt] = []
    for n, line in enumerate(lines, 1):
        try:
            out.append(Attempt.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"invalid attempt on line {n}: {exc}") from exc
    return tuple(out)
def summarize(attempts: Sequence[Attempt]) -> dict[str, Any]:
    steps: dict[str, dict[str, Any]] = {}
    for a in attempts:
        r = steps.setdefault(a.step, {"ok": 0, "flagged": 0, "refused": 0, "seconds_total": 0.0})
        r[a.result], r["seconds_total"] = r[a.result] + 1, r["seconds_total"] + a.seconds
    by_step = {k: {**v, "seconds_total": round(v["seconds_total"], 3)}
               for k, v in sorted(steps.items())}
    rf = dict(sorted(Counter(a.error for a in attempts if a.error).items()))
    fc = dict(sorted(Counter(c for a in attempts for c in a.failed_checks).items()))
    vr = dict(sorted(Counter(a.verdict for a in attempts if a.verdict).items()))
    return {"attempts": len(attempts), "first_at": attempts[0].at if attempts else None,
        "last_at": attempts[-1].at if attempts else None, "by_step": by_step,
        "refusals": rf, "failed_checks": fc, "verdicts": vr}
