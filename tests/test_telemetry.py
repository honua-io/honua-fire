"""Tests for the attempts log and telemetry command (rule R12)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from mcp.client import Client
from mcp.server.mcpserver.exceptions import ToolError

from honua_fire.bundle import Level, Receipt
from honua_fire.claims import CheckResult, CheckStatus, Claim, Stamp, Verdict
from honua_fire.cli import main as cli_main
from honua_fire.cli import open_session
from honua_fire.contract import Metric, Rule, Shape
from honua_fire.mcp import TOOLS, build_server
from honua_fire.report import Finding
from honua_fire.steps import Outcome
from honua_fire.telemetry import (
    ATTEMPT_SCHEMA,
    ATTEMPTS_NAME,
    Attempt,
    append_attempt,
    attempt_of,
    read_attempts,
    summarize,
)
from honua_fire.workspace import LEDGER_NAME, open_workspace

_T0 = datetime(2026, 7, 1, 10, 0, 0, 123456, tzinfo=UTC)
_T1 = _T0 + timedelta(seconds=1.25)
_T2 = _T0 + timedelta(seconds=3.5)
_DIGEST = "a" * 64


def _make_claim(verdict: Verdict = Verdict.INCONCLUSIVE) -> Claim:
    return Claim(
        schema_version="honua.fire.claim.v3",
        contract_digest=_DIGEST,
        contract_id="c1",
        study_id="s1",
        question="q",
        run_id="r1",
        verdict=verdict,
        stamps=(Stamp.EXPLORATORY, Stamp.SYNTHETIC),
        reasons=("r",),
        candidate="cand",
        baseline="base",
        metric=Metric.RMSE,
        units="pct",
        rule=Rule.DIRECTIONAL,
        bar=0.5,
        level=0.95,
        null_shape=Shape.NORMAL,
        effect=None,
        interval_low=None,
        interval_high=None,
        n_clusters=None,
        min_clusters=6,
        wins=None,
        losses=None,
        ties=None,
        worst_cluster=None,
        worst_difference=None,
        leave_one_out_low=None,
        leave_one_out_high=None,
        sign_flip_p=None,
        sign_flip_exact=None,
        undefined_clusters=(),
        checks=(),
        wording="INCONCLUSIVE: demonstration on synthetic data",
        does_not_show=("limit",),
    )


def _receipt(*, level: Level | None, problems: tuple[str, ...] = ()) -> Receipt:
    return Receipt(
        bundle_sha256=_DIGEST,
        level=level,
        problems=problems,
        notes=(),
        contract_digest=_DIGEST,
        run_id="r1",
        ledger_head="b" * 64,
        verdict=Verdict.INCONCLUSIVE,
        does_not_show=("limit",),
    )


def _call_mcp(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    async def _run() -> Any:
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(_run())


def _clock_seq(times: list[datetime]) -> Any:
    it = iter(times)
    return lambda: next(it)


def _demo_workspace(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    assert cli_main(["--workspace", str(ws), "demo", "clean"], clock=lambda: _T0) == 0
    capsys.readouterr()
    (ws / ATTEMPTS_NAME).unlink()
    return ws


def test_attempt_of_ok_flagged_causes_and_refused() -> None:
    """R12: attempt_of classifies ok, all three flagged causes, and refused."""
    ok_out = Outcome(
        step="replay",
        contract_digest=_DIGEST,
        receipt=_receipt(level=Level.L2_RECOMPUTED),
    )
    ok_att = attempt_of(
        at=_T0, surface="cli", step="replay", seconds=0.4, outcome=ok_out, refusal=None
    )
    assert ok_att.schema_version == ATTEMPT_SCHEMA
    assert ok_att.at == "2026-07-01T10:00:00.123456Z"
    assert ok_att.surface == "cli"
    assert ok_att.result == "ok"
    assert ok_att.error is None
    assert ok_att.message is None
    assert ok_att.contract_digest == _DIGEST
    assert ok_att.receipt_level == "L2_RECOMPUTED"
    assert ok_att.failed_checks == ()
    assert ok_att.findings == 0

    fail_out = Outcome(
        step="check_fit",
        contract_digest=_DIGEST,
        checks=(
            CheckResult(check="fit.model", status=CheckStatus.PASS),
            CheckResult(check="fit.licence", status=CheckStatus.FAIL, reason="bad"),
        ),
    )
    fail_att = attempt_of(
        at=_T0, surface="mcp", step="check_fit", seconds=0.1, outcome=fail_out, refusal=None
    )
    assert fail_att.result == "flagged"
    assert fail_att.failed_checks == ("fit.licence",)

    prob_out = Outcome(step="replay", receipt=_receipt(level=None, problems=("bad hash",)))
    prob_att = attempt_of(
        at=_T0, surface="cli", step="replay", seconds=0.2, outcome=prob_out, refusal=None
    )
    assert prob_att.result == "flagged"
    assert prob_att.receipt_level is None

    find_out = Outcome(
        step="check_report",
        findings=(Finding(line=1, text="1.5"),),
    )
    find_att = attempt_of(
        at=_T0, surface="cli", step="check_report", seconds=0.3, outcome=find_out, refusal=None
    )
    assert find_att.result == "flagged"
    assert find_att.findings == 1

    long_msg = "x" * 450
    ref_att = attempt_of(
        at=_T0 + timedelta(hours=2),
        surface="mcp",
        step="declare",
        seconds=0.5,
        outcome=None,
        refusal=ValueError(long_msg),
    )
    assert ref_att.result == "refused"
    assert ref_att.error == "ValueError"
    assert ref_att.message == "x" * 300
    assert ref_att.at == "2026-07-01T12:00:00.123456Z"
    assert ref_att.contract_digest is None
    assert ref_att.verdict is None


def test_attempt_of_requires_exactly_one_outcome_or_refusal() -> None:
    """R12: attempt_of refuses both or neither of outcome and refusal."""
    out = Outcome(step="declare")
    err = ValueError("boom")
    with pytest.raises(ValueError):
        attempt_of(at=_T0, surface="cli", step="declare", seconds=0.0, outcome=None, refusal=None)
    with pytest.raises(ValueError):
        attempt_of(at=_T0, surface="cli", step="declare", seconds=0.0, outcome=out, refusal=err)
    with pytest.raises(ValueError):
        attempt_of(
            at=_T0.replace(tzinfo=None),
            surface="cli",
            step="declare",
            seconds=0.0,
            outcome=out,
            refusal=None,
        )
    with pytest.raises(ValueError):
        attempt_of(at=_T0, surface="web", step="declare", seconds=0.0, outcome=out, refusal=None)


def test_append_read_round_trip_and_bad_line_number(tmp_path: Path) -> None:
    """R12: append/read round-trips cleanly and refuses a bad line with its line number."""
    ws = open_workspace(tmp_path)
    assert read_attempts(ws) == ()

    a1 = attempt_of(
        at=_T0, surface="cli", step="declare", seconds=0.1, outcome=Outcome(step="declare"),
        refusal=None,
    )
    a2 = attempt_of(
        at=_T1, surface="mcp", step="check_fit", seconds=0.2, outcome=None,
        refusal=ValueError("missing"),
    )
    append_attempt(ws, a1)
    append_attempt(ws, a2)
    assert read_attempts(ws) == (a1, a2)

    (tmp_path / ATTEMPTS_NAME).write_text(
        (tmp_path / ATTEMPTS_NAME).read_text(encoding="utf-8") + "{not json}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"line 3"):
        read_attempts(ws)


def test_summarize_matches_hand_written_expectation() -> None:
    """R12: summarize returns exact sorted counts and rounded seconds."""
    assert summarize(()) == {
        "attempts": 0,
        "first_at": None,
        "last_at": None,
        "by_step": {},
        "refusals": {},
        "failed_checks": {},
        "verdicts": {},
    }
    a1 = attempt_of(
        at=_T0, surface="cli", step="evaluate", seconds=0.1234,
        outcome=Outcome(
            step="evaluate",
            contract_digest=_DIGEST,
            checks=(
                CheckResult(check="fit.model", status=CheckStatus.FAIL, reason="bad"),
                CheckResult(check="time.asof", status=CheckStatus.FAIL, reason="late"),
            ),
            claim=_make_claim(Verdict.INVALID_EVALUATION),
        ),
        refusal=None,
    )
    a2 = attempt_of(
        at=_T1, surface="cli", step="declare", seconds=0.2,
        outcome=None, refusal=ValueError("missing"),
    )
    a3 = attempt_of(
        at=_T2, surface="mcp", step="declare", seconds=0.1,
        outcome=Outcome(step="declare", contract_digest=_DIGEST),
        refusal=None,
    )
    a4 = attempt_of(
        at=_T2, surface="cli", step="evaluate", seconds=0.1235,
        outcome=Outcome(
            step="evaluate",
            contract_digest=_DIGEST,
            checks=(CheckResult(check="fit.model", status=CheckStatus.FAIL, reason="again"),),
            claim=_make_claim(Verdict.INVALID_EVALUATION),
        ),
        refusal=None,
    )
    got = summarize([a1, a2, a3, a4])
    assert got == {
        "attempts": 4,
        "first_at": a1.at,
        "last_at": a4.at,
        "by_step": {
            "declare": {"ok": 1, "flagged": 0, "refused": 1, "seconds_total": 0.3},
            "evaluate": {"ok": 0, "flagged": 2, "refused": 0, "seconds_total": 0.247},
        },
        "refusals": {"ValueError": 1},
        "failed_checks": {"fit.model": 2, "time.asof": 1},
        "verdicts": {"INVALID_EVALUATION": 2},
    }
    assert list(got["by_step"]) == ["declare", "evaluate"]
    assert list(got["failed_checks"]) == ["fit.model", "time.asof"]


def test_cli_declare_evaluate_and_telemetry_with_fixed_clock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: CLI records refused/passed declare and evaluate, and telemetry records nothing."""
    ws = _demo_workspace(tmp_path, capsys)
    workspace = open_workspace(ws)
    ledger = ws / LEDGER_NAME

    code = cli_main(["--workspace", str(ws), "declare", "missing.json"], clock=lambda: _T0)
    assert code == 1
    assert not ledger.exists()
    capsys.readouterr()
    attempts = read_attempts(workspace)
    assert len(attempts) == 1
    assert attempts[0].surface == "cli"
    assert attempts[0].step == "declare"
    assert attempts[0].result == "refused"
    assert attempts[0].at == "2026-07-01T10:00:00.123456Z"
    assert attempts[0].seconds == 0.0
    assert attempts[0].error is not None

    code = cli_main(["--workspace", str(ws), "declare", "contract.json"], clock=lambda: _T1)
    assert code == 0
    assert ledger.exists()
    capsys.readouterr()
    attempts = read_attempts(workspace)
    assert len(attempts) == 2
    assert attempts[1].step == "declare"
    assert attempts[1].result == "ok"
    assert attempts[1].contract_digest is not None

    eval_argv = [
        "--workspace", str(ws), "evaluate",
        "contract.json", "record.json", "predictions.parquet",
        "--enrolment", "enrolment.parquet", "--truth", "truth.parquet",
        "--rerun", "rerun_control.json", "rerun_control.parquet",
        "--rerun", "rerun_mirror.json", "rerun_mirror.parquet",
        "--rerun", "rerun_draw.json", "rerun_draw.parquet",
    ]
    code = cli_main(eval_argv, clock=_clock_seq([_T1, _T2]))
    assert code in (0, 3)
    eval_out = json.loads(capsys.readouterr().out)
    attempts = read_attempts(workspace)
    assert len(attempts) == 3
    assert attempts[2].step == "evaluate"
    assert attempts[2].verdict == eval_out["claim"]["verdict"]
    assert attempts[2].contract_digest == eval_out["contract_digest"]
    assert attempts[2].seconds == pytest.approx(2.25)

    code = cli_main(["--workspace", str(ws), "telemetry"], clock=lambda: _T2)
    assert code == 0
    tel_out = json.loads(capsys.readouterr().out)
    assert tel_out == {"step": "telemetry", "summary": summarize(attempts)}
    assert len(read_attempts(workspace)) == 3


def test_cli_bad_workspace_and_unwritable_attempts_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: bad workspace records nothing and unwritable attempts log never alters CLI output."""
    missing = tmp_path / "does_not_exist"
    assert cli_main(["--workspace", str(missing), "declare", "c.json"], clock=lambda: _T0) == 1
    assert not missing.exists()
    capsys.readouterr()

    ws_ok = _demo_workspace(tmp_path / "ok", capsys)
    (ws_ok / ATTEMPTS_NAME).unlink(missing_ok=True)
    ws_dir = _demo_workspace(tmp_path / "dir", capsys)
    (ws_dir / ATTEMPTS_NAME).mkdir()

    assert cli_main(["--workspace", str(ws_ok), "declare", "contract.json"], clock=lambda: _T0) == 0
    out_ok = capsys.readouterr().out
    code_dir = cli_main(["--workspace", str(ws_dir), "declare", "contract.json"], clock=lambda: _T0)
    assert code_dir == 0
    out_dir = capsys.readouterr().out
    assert out_dir == out_ok
    assert (ws_dir / ATTEMPTS_NAME).is_dir()


def test_cli_refuses_out_naming_attempts_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: OUT naming attempts.jsonl is refused for report, canary, questions, and anchor."""
    ws = _demo_workspace(tmp_path, capsys)
    for argv in (
        ["--workspace", str(ws), "declare", "contract.json"],
        ["--workspace", str(ws), "canary", "record.json", "truth.parquet", ATTEMPTS_NAME],
        ["--workspace", str(ws), "report", "study.firebundle", ATTEMPTS_NAME],
        ["--workspace", str(ws), "questions", ATTEMPTS_NAME],
        ["--workspace", str(ws), "anchor", ATTEMPTS_NAME],
    ):
        code = cli_main(argv, clock=lambda: _T0)
        if argv[2] == "declare":
            assert code == 0
            capsys.readouterr()
        else:
            assert code == 1
            err = json.loads(capsys.readouterr().err)
            assert err["error"] == "ValueError"
            assert "attempts" in err["message"].lower()


def test_mcp_records_ok_and_refused_and_has_no_telemetry_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: MCP records ok and refused tools, ignores append OSError, and exposes no telemetry."""
    assert "telemetry" not in TOOLS
    ws = _demo_workspace(tmp_path, capsys)
    session = open_session(str(ws), None)
    server = build_server(session, clock=lambda: _T0)

    ok_res = _call_mcp(server, "declare", {"contract": "contract.json"})
    assert not ok_res.is_error
    bad_res = _call_mcp(server, "declare", {"contract": "missing.json"})
    assert bad_res.is_error
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("declare", {"contract": "still_missing.json"}))

    attempts = read_attempts(session.workspace)
    assert len(attempts) == 3
    assert attempts[0].surface == "mcp"
    assert attempts[0].step == "declare"
    assert attempts[0].result == "ok"
    assert attempts[1].surface == "mcp"
    assert attempts[1].step == "declare"
    assert attempts[1].result == "refused"
    assert attempts[1].error is not None
    assert attempts[2].result == "refused"

    ws2 = _demo_workspace(tmp_path / "dir", capsys)
    (ws2 / ATTEMPTS_NAME).mkdir()
    server2 = build_server(open_session(str(ws2), None), clock=lambda: _T0)
    res = _call_mcp(server2, "declare", {"contract": "contract.json"})
    assert not res.is_error
    assert isinstance(Attempt.model_validate_json(attempts[0].model_dump_json()), Attempt)


def test_append_attempt_mode_and_refuses_symlink(tmp_path: Path) -> None:
    """R12: append_attempt opens with mode 0o600 and refuses a symlinked attempts.jsonl."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    att = attempt_of(
        at=_T0, surface="cli", step="declare", seconds=0.1, outcome=Outcome(step="declare"),
        refusal=None,
    )
    append_attempt(ws, att)
    assert ((ws.root / ATTEMPTS_NAME).stat().st_mode & 0o777) == 0o600

    ws_link_dir = tmp_path / "ws_link"
    ws_link_dir.mkdir()
    ws_link = open_workspace(ws_link_dir)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("", encoding="utf-8")
    (ws_link.root / ATTEMPTS_NAME).symlink_to(outside)
    with pytest.raises(OSError):
        append_attempt(ws_link, att)
    assert outside.read_text(encoding="utf-8") == ""
