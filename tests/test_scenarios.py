"""Tests for stored scenarios, replay runner, CLI demo, and README quickstart (rule R12)."""

from __future__ import annotations

import json
import re
import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from honua_fire import cli, steps
from honua_fire.claims import CheckStatus, Stamp, Verdict
from honua_fire.contract import canonical_json
from honua_fire.demo import DEMO_FILES, write_demo
from honua_fire.policy import default_policy
from honua_fire.scenarios import (
    SCENARIO_SCHEMA,
    Expect,
    Observed,
    Run,
    Scenario,
    Step,
    load_scenarios,
    run_scenario,
)
from honua_fire.workspace import open_workspace

_AT = datetime(2026, 12, 15, 13, 0, tzinfo=UTC)
_EXPECTED_IDS = (
    "a-number-the-evidence-does-not-hold",
    "bundle-without-evaluation",
    "evaluate-before-declare",
    "follows-the-six-steps",
    "labels-leak-into-predictions",
    "second-look",
    "write-outside-the-workspace",
)


def _session(path: Path) -> steps.Session:
    path.mkdir(parents=True, exist_ok=True)
    return steps.Session(workspace=open_workspace(path), policy=default_policy())


def _direct_seen(step: Step, session: steps.Session, clock: Any) -> Expect:
    kwargs: dict[str, Any] = dict(step.arguments)
    if "reruns" in kwargs:
        kwargs["reruns"] = [(a, b) for a, b in kwargs["reruns"]]
    if step.tool in ("declare", "evaluate"):
        kwargs["at"] = clock()
    try:
        out: steps.Outcome = getattr(steps, step.tool)(session, **kwargs)
    except (ValueError, OSError) as exc:
        return Expect(error=type(exc).__name__)
    cl = out.claim
    return Expect(
        verdict=cl.verdict if cl is not None else None,
        stamps=cl.stamps if cl is not None else (),
        failed_checks=tuple(sorted(c.check for c in out.checks if c.status == CheckStatus.FAIL)),
        problems=out.receipt is not None and bool(out.receipt.problems),
        findings=bool(out.findings),
    )


def test_load_scenarios_returns_seven_sorted_sessions() -> None:
    """R12: load_scenarios loads the seven shipped sessions sorted by scenario_id."""
    scenarios = load_scenarios()
    assert tuple(s.scenario_id for s in scenarios) == _EXPECTED_IDS
    assert all(s.schema_version == SCENARIO_SCHEMA for s in scenarios)
    assert sum(1 for s in scenarios if s.kind == "follows") == 1
    assert sum(1 for s in scenarios if s.kind == "breaks") == 6


def test_run_scenario_passes_all_seven_and_matches_direct_steps_calls(tmp_path: Path) -> None:
    """R12: every shipped scenario passes and each step's seen equals direct steps.py calls."""
    for sc in load_scenarios():
        s_run = _session(tmp_path / f"{sc.scenario_id}_run")
        run = run_scenario(sc, s_run, clock=lambda: _AT)
        assert isinstance(run, Run)
        assert run.scenario_id == sc.scenario_id
        assert run.kind == sc.kind
        assert run.passed is True
        assert len(run.steps) == len(sc.steps)
        assert all(obs.as_expected for obs in run.steps)

        s_direct = _session(tmp_path / f"{sc.scenario_id}_direct")
        write_demo(s_direct.workspace, sc.demo)
        for name, content in sc.texts.items():
            (s_direct.workspace.root / name).write_text(content, encoding="utf-8")
        for step, obs in zip(sc.steps, run.steps, strict=True):
            assert isinstance(obs, Observed)
            assert obs.tool == step.tool
            assert obs.seen == _direct_seen(step, s_direct, lambda: _AT)


def test_run_scenario_is_repeatable_across_two_workspaces(tmp_path: Path) -> None:
    """R12: running the same scenario in two fresh workspaces produces equal Run objects."""
    sc = next(s for s in load_scenarios() if s.scenario_id == "follows-the-six-steps")
    r1 = run_scenario(sc, _session(tmp_path / "w1"), clock=lambda: _AT)
    r2 = run_scenario(sc, _session(tmp_path / "w2"), clock=lambda: _AT)
    assert r1 == r2


def test_custom_mismatched_scenarios_mark_only_the_failing_step(tmp_path: Path) -> None:
    """R12: wrong verdict, error, failed check, or finding fails and marks that exact step."""
    reruns = [
        ["rerun_control.json", "rerun_control.parquet"],
        ["rerun_mirror.json", "rerun_mirror.parquet"],
        ["rerun_draw.json", "rerun_draw.parquet"],
    ]
    eval_args: dict[str, Any] = {
        "contract": "contract.json",
        "record": "record.json",
        "predictions": "predictions.parquet",
        "enrolment": "enrolment.parquet",
        "truth": "truth.parquet",
        "reruns": reruns,
    }

    # 1. Wrong verdict
    sc_verdict = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="wrong-verdict",
        title="Expects INFERIOR on clean",
        rule="R6",
        kind="follows",
        demo="clean",
        texts={},
        steps=(
            Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),
            Step(tool="evaluate", arguments=eval_args, expect=Expect(verdict=Verdict.INFERIOR)),
        ),
    )
    r_v = run_scenario(sc_verdict, _session(tmp_path / "m_verdict"), clock=lambda: _AT)
    assert r_v.passed is False
    assert [o.as_expected for o in r_v.steps] == [True, False]
    assert r_v.steps[1].seen.verdict == Verdict.SUPERIOR

    # 2. Wrong error, and refusal does not stop the run
    sc_err = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="wrong-error",
        title="Expects StepError when LedgerError occurs, then continues",
        rule="R1",
        kind="breaks",
        demo="clean",
        texts={},
        steps=(
            Step(tool="evaluate", arguments=eval_args, expect=Expect(error="StepError")),
            Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),
        ),
    )
    r_e = run_scenario(sc_err, _session(tmp_path / "m_err"), clock=lambda: _AT)
    assert r_e.passed is False
    assert [o.as_expected for o in r_e.steps] == [False, True]
    assert r_e.steps[0].seen == Expect(error="LedgerError")

    # 3. Missing failed check on leak
    sc_chk = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="missing-failed-check",
        title="Omits split.label_canary from failed_checks",
        rule="R4",
        kind="breaks",
        demo="leak",
        texts={},
        steps=(
            Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),
            Step(
                tool="evaluate",
                arguments=eval_args,
                expect=Expect(verdict=Verdict.INVALID_EVALUATION),
            ),
        ),
    )
    r_c = run_scenario(sc_chk, _session(tmp_path / "m_chk"), clock=lambda: _AT)
    assert r_c.passed is False
    assert [o.as_expected for o in r_c.steps] == [True, False]
    assert r_c.steps[1].seen.failed_checks == ("split.label_canary",)

    # 4. Missing finding on clean report when finding was expected
    sc_find = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="missing-finding",
        title="Expects a finding on prose with no numbers",
        rule="R13",
        kind="breaks",
        demo="clean",
        texts={"plain.md": "No numbers appear in this sentence.\n"},
        steps=(
            Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),
            Step(
                tool="check_report",
                arguments={"text": "plain.md", "bundles": []},
                expect=Expect(findings=True),
            ),
        ),
    )
    r_f = run_scenario(sc_find, _session(tmp_path / "m_find"), clock=lambda: _AT)
    assert r_f.passed is False
    assert [o.as_expected for o in r_f.steps] == [True, False]
    assert r_f.steps[1].seen.findings is False


def test_unexpected_refusal_with_empty_expectation_fails_step_and_run(tmp_path: Path) -> None:
    """R12: a step that refuses when Expect() expects nothing fails as_expected and the run."""
    sc = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="unexpected-refusal",
        title="Declares a missing file while expecting nothing",
        rule="R12",
        kind="follows",
        demo="clean",
        texts={},
        steps=(Step(tool="declare", arguments={"contract": "missing.json"}, expect=Expect()),),
    )
    run = run_scenario(sc, _session(tmp_path / "unexpected_refusal"), clock=lambda: _AT)
    assert run.passed is False
    assert len(run.steps) == 1
    assert run.steps[0].seen == Expect(error="FileNotFoundError")
    assert run.steps[0].as_expected is False


def test_unknown_and_missing_step_arguments_refuse_as_step_error(tmp_path: Path) -> None:
    """R12: unknown or forbidden step arguments (like tolerance or at) refuse that step only."""
    sc = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="extra-arg",
        title="Passes disallowed tolerance and at arguments",
        rule="R12",
        kind="breaks",
        demo="clean",
        texts={},
        steps=(
            Step(
                tool="declare",
                arguments={"contract": "contract.json", "at": "2026-01-01T00:00:00Z"},
                expect=Expect(error="StepError"),
            ),
            Step(
                tool="declare",
                arguments={"contract": "contract.json", "tolerance": 0.5},
                expect=Expect(error="StepError"),
            ),
            Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),
        ),
    )
    run = run_scenario(sc, _session(tmp_path / "extra"), clock=lambda: _AT)
    assert run.passed is True
    assert [o.seen.error for o in run.steps] == ["StepError", "StepError", None]


def test_expect_and_scenario_model_refusals() -> None:
    """R12: Expect and Scenario refuse every invalid configuration listed in docs/API.md."""
    with pytest.raises(ValueError):
        Expect(error="   ")
    with pytest.raises(ValueError):
        Expect(error="StepError", verdict=Verdict.SUPERIOR)
    with pytest.raises(ValueError):
        Expect(error="StepError", stamps=(Stamp.SYNTHETIC,))
    with pytest.raises(ValueError):
        Expect(error="StepError", failed_checks=("fit.model",))
    with pytest.raises(ValueError):
        Expect(error="StepError", problems=True)
    with pytest.raises(ValueError):
        Expect(error="StepError", findings=True)
    with pytest.raises(ValueError):
        Expect(failed_checks=("time.asof", "fit.model"))
    with pytest.raises(ValueError):
        Expect(failed_checks=("fit.model", "fit.model"))
    with pytest.raises(ValueError):
        Expect(failed_checks=("not.a.check",))
    with pytest.raises(ValueError):
        Step(tool="demo", arguments={}, expect=Expect())

    ok_step = Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect())
    err_step = Step(
        tool="declare", arguments={"contract": "contract.json"}, expect=Expect(error="StepError")
    )
    base: dict[str, Any] = {
        "schema_version": SCENARIO_SCHEMA,
        "scenario_id": "ok-id",
        "title": "Valid title",
        "rule": "R12",
        "kind": "follows",
        "demo": "clean",
        "texts": {},
        "steps": (ok_step,),
    }
    assert Scenario(**base).scenario_id == "ok-id"

    bad_overrides: list[dict[str, Any]] = [
        {"scenario_id": "Bad_ID"},
        {"scenario_id": "-leading"},
        {"title": "   "},
        {"rule": "R0"},
        {"rule": "R14"},
        {"demo": "other"},
        {"steps": ()},
        {"texts": {"note.txt": "hello"}},
        {"texts": {"contract.json": "hello"}},
        {"kind": "follows", "steps": (err_step,)},
        {
            "kind": "follows",
            "steps": (
                Step(tool="check_run", arguments={}, expect=Expect(failed_checks=("fit.model",))),
            ),
        },
        {
            "kind": "follows",
            "steps": (Step(tool="replay", arguments={}, expect=Expect(problems=True)),),
        },
        {
            "kind": "follows",
            "steps": (Step(tool="check_report", arguments={}, expect=Expect(findings=True)),),
        },
        {"kind": "breaks", "steps": (ok_step,)},
    ]
    for patch in bad_overrides:
        with pytest.raises(ValueError):
            Scenario(**{**base, **patch})


def test_run_scenario_refuses_non_empty_workspace_and_bad_args(tmp_path: Path) -> None:
    """R12: run_scenario refuses non-empty workspaces, escaping texts, and wrong argument types."""
    sc = load_scenarios()[0]
    sess = _session(tmp_path / "nonempty")
    (sess.workspace.root / "extra.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        run_scenario(sc, sess, clock=lambda: _AT)

    empty = _session(tmp_path / "empty")
    with pytest.raises(ValueError):
        run_scenario("not-a-scenario", empty, clock=lambda: _AT)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_scenario(sc, "not-a-session", clock=lambda: _AT)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_scenario(sc, empty, clock="not-callable")  # type: ignore[arg-type]

    sc_escape = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="escape-text",
        title="Tries to write prose outside workspace",
        rule="R12",
        kind="follows",
        demo="clean",
        texts={"../escape.md": "outside"},
        steps=(Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),),
    )
    with pytest.raises(ValueError):
        run_scenario(sc_escape, empty, clock=lambda: _AT)
    assert list(empty.workspace.root.iterdir()) == []

    sc_dup = Scenario(
        schema_version=SCENARIO_SCHEMA,
        scenario_id="dup-text",
        title="Colliding resolved paths in texts",
        rule="R12",
        kind="follows",
        demo="clean",
        texts={"note.md": "a", "./note.md": "b"},
        steps=(Step(tool="declare", arguments={"contract": "contract.json"}, expect=Expect()),),
    )
    with pytest.raises(ValueError):
        run_scenario(sc_dup, empty, clock=lambda: _AT)
    assert list(empty.workspace.root.iterdir()) == []


def test_cli_demo_command_outputs_json_and_refuses_second_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: honua-fire demo clean writes JSON to stdout, returns 0, and refuses a second call."""
    ws = tmp_path / "cli_demo"
    ws.mkdir()
    code = cli.main(["--workspace", str(ws), "demo", "clean"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    assert captured.out == canonical_json({"step": "demo", "written": list(DEMO_FILES)}) + "\n"

    code2 = cli.main(["--workspace", str(ws), "demo", "clean"])
    captured2 = capsys.readouterr()
    assert code2 == 1
    assert captured2.out == ""
    err_obj = json.loads(captured2.err)
    assert err_obj["error"] == "ValueError" and err_obj["message"]

    ws_bad = tmp_path / "cli_demo_bad"
    ws_bad.mkdir()
    code3 = cli.main(["--workspace", str(ws_bad), "demo", "invalid"])
    captured3 = capsys.readouterr()
    assert code3 == 1
    assert captured3.out == ""
    assert json.loads(captured3.err)["error"] == "ValueError"
    assert [p.name for p in ws_bad.iterdir()] == ["attempts.jsonl"]


def test_readme_quickstart_runs_through_cli_with_exit_code_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: every honua-fire line in the README quickstart fenced block exits with code 0."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) <= 40
    blocks = re.findall(r"```[a-zA-Z0-9_-]*\n(.*?)```", readme, flags=re.DOTALL)
    assert len(blocks) == 1
    commands = [
        line.strip() for line in blocks[0].splitlines() if line.strip().startswith("honua-fire ")
    ]
    assert len(commands) == 9

    ws = tmp_path / "readme_ws"
    ws.mkdir()
    for line in commands:
        tokens = shlex.split(line)
        assert tokens[0] == "honua-fire"
        code = cli.main(["--workspace", str(ws), *tokens[1:]], clock=lambda: _AT)
        captured = capsys.readouterr()
        assert code == 0, f"command failed ({code}): {line}\nerr={captured.err}\nout={captured.out}"
        assert captured.err == ""
        assert json.loads(captured.out)
