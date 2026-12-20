"""Tests for the honua-fire MCP server over steps.py (rule R12)."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mcp
import pytest
from mcp.client import Client
from mcp.server.mcpserver.exceptions import ToolError
from prior_helper import example_policy, example_prior_work, write_example_policy

from honua_fire import steps
from honua_fire.candidates import read_candidates
from honua_fire.cli import main as cli_main
from honua_fire.cli import open_session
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
)
from honua_fire.enrolment import make_enrolment, write_enrolment
from honua_fire.mcp import EXTRA_TOOLS, TOOLS, build_server, main
from honua_fire.modelcards import load_model_cards
from honua_fire.policy import default_policy
from honua_fire.predictions import (
    make_predictions,
    make_truth,
    read_truth,
    write_predictions,
    write_truth,
)
from honua_fire.priorwork import register_digest
from honua_fire.run import Area, Fold, InputUse, RunPlan, RunRecord
from honua_fire.scenarios import Expect, Step
from honua_fire.telemetry import read_attempts
from honua_fire.workspace import LEDGER_NAME, open_workspace

_AT_DECLARE = datetime(2026, 7, 1, 10, 0, 1, 123456, tzinfo=UTC)
_AT_EVAL = datetime(2026, 7, 1, 12, 30, 5, 654321, tzinfo=UTC)
_VALID = datetime(2026, 7, 1, 18, 0, tzinfo=UTC)
_ISSUED = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_DATA_FROM = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
_DATA_TO = datetime(2026, 7, 1, 6, 0, tzinfo=UTC)
_LABELS_UNTIL = datetime(2026, 6, 30, 0, 0, tzinfo=UTC)
_HEX_A = "a" * 64
_HEX_B = "b" * 64


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.write_text(canonical_json(doc) + "\n", encoding="utf-8")


def _snapshot_tree(root: Path) -> dict[str, bytes | str]:
    snap: dict[str, bytes | str] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            snap[rel] = f"symlink:{path.readlink()}"
        elif path.is_dir():
            snap[rel] = "dir"
        else:
            snap[rel] = path.read_bytes()
    return snap


def _build_study(
    ws_dir: Path,
    *,
    fitted: bool = False,
    cand_offset: float = 0.1,
    base_offsets: list[float] | None = None,
    bar: float = 0.2,
    plan_model_card: str | None = None,
) -> dict[str, Any]:
    """Write a complete, valid study into ws_dir for MCP and steps.py comparisons."""
    ws_dir.mkdir(parents=True, exist_ok=True)
    clusters = [f"fire:c{i:02d}" for i in range(6)]
    if base_offsets is None:
        base_offsets = [1.0 + 0.05 * i for i in range(6)]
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
            cand_preds.append(t_val + cand_offset)
            base_preds.append(t_val + base_offsets[i])

    enrolment = make_enrolment(
        {
            "unit_id": unit_ids,
            "cluster_id": cluster_ids,
            "valid_at": [_VALID] * len(unit_ids),
            "decide_by": [_ISSUED] * len(unit_ids),
        }
    )
    contract = Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id="c_mcp",
        study_id="study_mcp",
        question="Does cand reduce MAE compared with base on fuel moisture?",
        unit=Entity(namespace="u", description="station hour"),
        cluster=Entity(namespace="fire", description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=bar),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=enrolment.digest(),
        ),
        status=Status.CONFIRMATORY,
    )
    if plan_model_card is None:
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
        weights_sha = None
        weights_lic = None
    else:
        card = load_model_cards()[plan_model_card]
        plan = RunPlan(
            model_card=plan_model_card,
            model_inputs=tuple(inp.source for inp in card.inputs),
            input_sources=tuple(inp.source for inp in card.inputs),
            variables=(card.outputs.variables[0],),
            area=Area(west=-120.0, south=35.0, east=-115.0, north=40.0),
            lead_hours=(6,) if card.lead is not None else (),
            valid_from=_VALID,
            valid_to=_VALID,
        )
        weights_sha = card.weights.sha256 or _HEX_A
        weights_lic = card.licence

    folds = (
        Fold(
            scored=tuple(clusters),
            fitted_on=("fire:train0",) if fitted else (),
            labels_until=_LABELS_UNTIL if fitted else None,
        ),
    )
    inputs = tuple(
        InputUse(
            source=src,
            data_from=_DATA_FROM,
            data_to=_DATA_TO,
            latest_offset_hours=-6.0,
            digest=_HEX_B,
        )
        for src in plan.input_sources
    )
    record = RunRecord(
        schema_version="honua.fire.run.v2",
        run_id="run_mcp",
        plan=plan,
        started_at=_DATA_TO,
        finished_at=_ISSUED,
        code_version="0.1.0",
        code_digest=_HEX_A,
        weights_sha256=weights_sha,
        weights_licence=weights_lic,
        fitted=fitted,
        label_version="lbl_v1" if fitted else None,
        folds=folds,
        inputs=inputs,
        seed=7,
        device="cpu",
        synthetic=False,
        cost=None,
    )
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
        run_id="run_mcp",
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="pct",
        synthetic=False,
        label_version="lbl_v1",
    )
    _write_json(ws_dir / "contract.json", contract.model_dump(mode="json"))
    _write_json(ws_dir / "plan.json", plan.model_dump(mode="json"))
    _write_json(ws_dir / "record.json", record.model_dump(mode="json"))
    write_enrolment(enrolment, ws_dir / "enrolment.parquet")
    write_predictions(preds, ws_dir / "preds.parquet")
    write_truth(truth, ws_dir / "truth.parquet")
    return {"contract": contract, "plan": plan, "record": record, "preds": preds, "truth": truth}


def _add_clean_reruns(ws_dir: Path, study: dict[str, Any], canary_dir: Path) -> list[list[str]]:
    record: RunRecord = study["record"]
    preds = study["preds"]
    pairs: list[list[str]] = []

    def _write_rerun(rid: str, label_ver: str) -> list[str]:
        r_rec = record.model_copy(update={"run_id": rid, "label_version": label_ver})
        cols = {name: preds.table[name].to_pylist() for name in preds.table.column_names}
        r_preds = make_predictions(cols, units=preds.units, synthetic=False, run_id=rid)
        rec_name = f"{rid}.json"
        pred_name = f"{rid}.parquet"
        _write_json(ws_dir / rec_name, r_rec.model_dump(mode="json"))
        write_predictions(r_preds, ws_dir / pred_name)
        return [rec_name, pred_name]

    pairs.append(_write_rerun("rerun_control", study["truth"].label_version))
    for idx, truth_file in enumerate(sorted(canary_dir.glob("*.parquet"))):
        t_obj = read_truth(truth_file)
        pairs.append(_write_rerun(f"rerun_ans_{idx}", t_obj.label_version))
    return pairs


def _strip_bundle_hash(payload: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    if isinstance(out.get("receipt"), dict):
        out["receipt"].pop("bundle_sha256", None)
    return out


def _result_text(result: Any) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content)


def _parse_trailing_error(text: str) -> dict[str, Any]:
    marker = '{"error":'
    pos = text.find(marker)
    assert pos != -1, f"expected JSON refusal line at end of {text!r}"
    tail = text[pos:]
    doc = json.loads(tail)
    assert tail == canonical_json(doc), f"refusal tail not canonical JSON: {tail!r}"
    return doc


def test_server_lists_twelve_tools_no_resources_or_prompts_and_ordered_instructions(
    tmp_path: Path,
) -> None:
    """R12: server lists twelve tools with descriptions, no resources/prompts, ordered steps."""
    ws = tmp_path / "ws_list"
    ws.mkdir()
    session = open_session(str(ws), None)
    server = build_server(session)

    assert server.name == "honua-fire"
    instructions = (server.instructions or "").lower()
    assert "propose candidate questions first (sources and studies, then propose)" in instructions
    assert "declare only the question the owner picks" in instructions
    ordered_steps = ["declare", "check-fit", "run", "evaluate", "bundle", "report"]
    pre_pos = instructions.index("sources")
    studies_pos = instructions.index("studies", pre_pos)
    propose_pos = instructions.index("propose", studies_pos)
    positions = [pre_pos, studies_pos, propose_pos] + [
        instructions.index(step) for step in ordered_steps
    ]
    assert positions == sorted(positions), f"steps out of order in {server.instructions!r}"

    async def _run() -> None:
        async with Client(server) as client:
            tools_res = await client.list_tools()
            names = [tool.name for tool in tools_res.tools]
            assert names == list(TOOLS) + list(EXTRA_TOOLS)
            assert len(names) == 12
            for tool in tools_res.tools:
                assert tool.description and "." in tool.description
                assert tool.output_schema is not None
            assert (await client.list_resources()).resources == []
            assert (await client.list_resource_templates()).resource_templates == []
            assert (await client.list_prompts()).prompts == []

    asyncio.run(_run())


def test_full_nine_tool_chain_matches_steps_py_and_ledger_bytes(tmp_path: Path) -> None:
    """R12: all nine MCP tools match direct steps.py calls and produce identical ledger bytes."""
    ws_mcp = tmp_path / "ws_mcp"
    ws_direct = tmp_path / "ws_direct"
    study_mcp = _build_study(ws_mcp, fitted=True)
    study_direct = _build_study(ws_direct, fitted=True)

    pol = write_example_policy(tmp_path / "mcp_policy.json")
    sess_mcp = open_session(str(ws_mcp), str(pol))
    sess_direct = steps.Session(workspace=open_workspace(ws_direct), policy=example_policy())
    times = iter([_AT_DECLARE] * 8 + [_AT_EVAL] * 10)
    server = build_server(sess_mcp, clock=lambda: next(times))

    async def _run() -> None:
        async with Client(server) as client:
            res = await client.call_tool("declare", {"contract": "contract.json"})
            assert not res.is_error
            assert res.structured_content == steps.declare(
                sess_direct, "contract.json", at=_AT_DECLARE
            ).model_dump(mode="json")

            res = await client.call_tool(
                "check_fit", {"contract": "contract.json", "plan": "plan.json"}
            )
            assert not res.is_error
            assert res.structured_content == steps.check_fit(
                sess_direct, "contract.json", "plan.json"
            ).model_dump(mode="json")

            res = await client.call_tool(
                "check_run",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                },
            )
            assert not res.is_error
            assert res.structured_content == steps.check_run(
                sess_direct,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
            ).model_dump(mode="json")

            res = await client.call_tool(
                "canary", {"record": "record.json", "truth": "truth.parquet", "out": "canaries"}
            )
            assert not res.is_error
            assert res.structured_content == steps.canary(
                sess_direct, "record.json", "truth.parquet", "canaries"
            ).model_dump(mode="json")

            reruns_mcp = _add_clean_reruns(ws_mcp, study_mcp, ws_mcp / "canaries")
            reruns_direct = _add_clean_reruns(ws_direct, study_direct, ws_direct / "canaries")
            rerun_tuples = tuple((r, p) for r, p in reruns_direct)

            res = await client.call_tool(
                "evaluate",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                    "truth": "truth.parquet",
                    "reruns": reruns_mcp,
                },
            )
            assert not res.is_error
            assert res.structured_content == steps.evaluate(
                sess_direct,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=rerun_tuples,
                at=_AT_EVAL,
            ).model_dump(mode="json")

            res = await client.call_tool(
                "bundle",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                    "truth": "truth.parquet",
                    "reruns": reruns_mcp,
                    "out": "study.firebundle",
                },
            )
            assert not res.is_error
            assert res.structured_content == steps.bundle(
                sess_direct,
                "contract.json",
                "record.json",
                "preds.parquet",
                enrolment="enrolment.parquet",
                truth="truth.parquet",
                reruns=rerun_tuples,
                out="study.firebundle",
            ).model_dump(mode="json")

            res = await client.call_tool("replay", {"bundle": "study.firebundle"})
            assert not res.is_error
            assert res.structured_content is not None
            assert _strip_bundle_hash(res.structured_content) == _strip_bundle_hash(
                steps.replay(sess_direct, "study.firebundle").model_dump(mode="json")
            )

            res = await client.call_tool(
                "report", {"bundle": "study.firebundle", "out": "report.md"}
            )
            assert not res.is_error
            assert res.structured_content is not None
            assert _strip_bundle_hash(res.structured_content) == _strip_bundle_hash(
                steps.report(sess_direct, "study.firebundle", "report.md").model_dump(mode="json")
            )

            res = await client.call_tool(
                "check_report", {"text": "report.md", "bundles": ["study.firebundle"]}
            )
            assert not res.is_error
            assert res.structured_content == steps.check_report(
                sess_direct, "report.md", ("study.firebundle",)
            ).model_dump(mode="json")

    asyncio.run(_run())
    assert (ws_mcp / LEDGER_NAME).read_bytes() == (ws_direct / LEDGER_NAME).read_bytes()


def test_bundle_without_truth_and_forecast_without_truth_via_mcp(tmp_path: Path) -> None:
    """R12: MCP evaluate omits truth for FORECAST_NO_TRUTH and bundle honors include_truth false."""
    ws = tmp_path / "ws_opt"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "opt_policy.json")
    server = build_server(open_session(str(ws), str(pol)), clock=lambda: _AT_DECLARE)

    async def _run() -> None:
        async with Client(server) as client:
            assert not (await client.call_tool("declare", {"contract": "contract.json"})).is_error
            ev = await client.call_tool(
                "evaluate",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                },
            )
            assert not ev.is_error and ev.structured_content is not None
            assert ev.structured_content["claim"]["verdict"] == "FORECAST_NO_TRUTH"

            ev_t = await client.call_tool(
                "evaluate",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                    "truth": "truth.parquet",
                },
            )
            assert not ev_t.is_error
            bnd = await client.call_tool(
                "bundle",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                    "truth": "truth.parquet",
                    "out": "redacted.firebundle",
                    "include_truth": False,
                },
            )
            assert not bnd.is_error

    asyncio.run(_run())
    with zipfile.ZipFile(ws / "redacted.firebundle", "r") as zf:
        assert "truth.parquet" not in zf.namelist()
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert manifest["truth_included"] is False
    assert manifest["truth_digest"] is not None


def test_refusals_return_canonical_json_error_and_leave_workspace_unchanged(
    tmp_path: Path,
) -> None:
    """R12: refusals return error results ending with canonical JSON and touch no files."""
    ws = tmp_path / "ws_refuse"
    _build_study(ws, fitted=False)
    outside = tmp_path / "outside_contract.json"
    outside.write_text((ws / "contract.json").read_text(encoding="utf-8"), encoding="utf-8")
    (ws / "bad_contract.json").write_text('{"schema_version":"bad"}\n', encoding="utf-8")
    server = build_server(open_session(str(ws), None), clock=lambda: _AT_EVAL)

    cases: tuple[tuple[str, str, dict[str, Any], str], ...] = (
        (
            "eval_before_declare",
            "evaluate",
            {
                "contract": "contract.json",
                "record": "record.json",
                "predictions": "preds.parquet",
                "enrolment": "enrolment.parquet",
                "truth": "truth.parquet",
            },
            "LedgerError",
        ),
        ("outside_place", "declare", {"contract": "../outside_contract.json"}, "StepError"),
        ("missing_file", "declare", {"contract": "does_not_exist.json"}, "FileNotFoundError"),
        ("bad_contract", "declare", {"contract": "bad_contract.json"}, "ValidationError"),
        (
            "rerun_not_a_pair_one",
            "evaluate",
            {
                "contract": "contract.json",
                "record": "record.json",
                "predictions": "preds.parquet",
                "enrolment": "enrolment.parquet",
                "truth": "truth.parquet",
                "reruns": [["only_one.json"]],
            },
            "StepError",
        ),
        (
            "rerun_not_a_pair_three",
            "bundle",
            {
                "contract": "contract.json",
                "record": "record.json",
                "predictions": "preds.parquet",
                "enrolment": "enrolment.parquet",
                "truth": "truth.parquet",
                "reruns": [["a.json", "b.parquet", "c.parquet"]],
                "out": "never.firebundle",
            },
            "StepError",
        ),
    )

    async def _run() -> None:
        async with Client(server) as client:
            for label, tool_name, args, expected_err in cases:
                before = _snapshot_tree(ws)
                res = await client.call_tool(tool_name, args)
                assert res.is_error, label
                doc = _parse_trailing_error(_result_text(res))
                assert set(doc) == {"error", "message"}, label
                assert doc["error"] == expected_err, (label, doc)
                assert doc["message"], label
                after = {k: v for k, v in _snapshot_tree(ws).items() if k != "attempts.jsonl"}
                assert after == {k: v for k, v in before.items() if k != "attempts.jsonl"}, label

    asyncio.run(_run())

    # Direct server.call_tool preserves the refusal as the ToolError's cause chain
    async def _check_cause() -> None:
        with pytest.raises(ToolError) as exc_info:
            await server.call_tool("declare", {"contract": "does_not_exist.json"})
        inner = exc_info.value.__cause__
        assert isinstance(inner, ToolError)
        assert isinstance(inner.__cause__, FileNotFoundError)

    asyncio.run(_check_cause())


def test_unexpected_fault_is_not_turned_into_canonical_tool_error(tmp_path: Path) -> None:
    """R12: non-ValueError non-OSError faults are not converted to canonical ToolError text."""
    ws = tmp_path / "ws_fault"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "fault_policy.json")

    def _bad_clock() -> datetime:
        raise RuntimeError("secret internal crash")

    server = build_server(open_session(str(ws), str(pol)), clock=_bad_clock)

    async def _run() -> None:
        async with Client(server) as client:
            res = await client.call_tool("declare", {"contract": "contract.json"})
            assert res.is_error
            text = _result_text(res)
            assert "secret internal crash" not in text
            assert "RuntimeError" not in text

    asyncio.run(_run())


def test_failed_check_problem_bundle_and_finding_are_results_not_errors(tmp_path: Path) -> None:
    """R12: failed checks, problem bundles, and report findings return normal results not errors."""
    ws = tmp_path / "ws_nonerror"
    _build_study(ws, fitted=False, plan_model_card="corrdiff_us_gefs_hrrr")
    (ws / "corrupt.firebundle").write_bytes(b"not a zip")
    (ws / "bad_prose.md").write_text("The model improved accuracy by 42.5%.\n", encoding="utf-8")
    server = build_server(open_session(str(ws), None), clock=lambda: _AT_DECLARE)

    async def _run() -> None:
        async with Client(server) as client:
            fit_res = await client.call_tool(
                "check_fit", {"contract": "contract.json", "plan": "plan.json"}
            )
            assert not fit_res.is_error and fit_res.structured_content is not None
            assert any(
                c["check"] == "fit.licence" and c["status"] == "FAIL"
                for c in fit_res.structured_content["checks"]
            )

            rep_res = await client.call_tool("replay", {"bundle": "corrupt.firebundle"})
            assert not rep_res.is_error and rep_res.structured_content is not None
            assert rep_res.structured_content["receipt"]["problems"]

            chk_res = await client.call_tool(
                "check_report", {"text": "bad_prose.md", "bundles": []}
            )
            assert not chk_res.is_error and chk_res.structured_content is not None
            assert any(f["text"] == "42.5%" for f in chk_res.structured_content["findings"])

    asyncio.run(_run())


def test_unlisted_arguments_ignored_and_missing_required_argument_refused(tmp_path: Path) -> None:
    """R12: unlisted arguments change nothing and a missing required argument calls nothing."""
    ws_clean = tmp_path / "ws_clean"
    ws_extra = tmp_path / "ws_extra"
    _build_study(ws_clean, fitted=False)
    _build_study(ws_extra, fitted=False)

    clock_calls = 0

    def _counting_clock() -> datetime:
        nonlocal clock_calls
        clock_calls += 1
        return _AT_DECLARE

    pol = write_example_policy(tmp_path / "extra_policy.json")
    server_clean = build_server(open_session(str(ws_clean), str(pol)), clock=lambda: _AT_DECLARE)
    server_extra = build_server(open_session(str(ws_extra), str(pol)), clock=_counting_clock)

    async def _run() -> None:
        async with Client(server_extra) as client_extra, Client(server_clean) as client_clean:
            before = _snapshot_tree(ws_extra)
            missing_res = await client_extra.call_tool("declare", {})
            assert missing_res.is_error
            assert clock_calls == 0
            assert _snapshot_tree(ws_extra) == before

            res_clean = await client_clean.call_tool("declare", {"contract": "contract.json"})
            res_extra = await client_extra.call_tool(
                "declare",
                {
                    "contract": "contract.json",
                    "at": "1999-01-01T00:00:00Z",
                    "alpha": 0.99,
                    "workspace": str(tmp_path),
                    "policy": str(tmp_path / "other.json"),
                },
            )
            assert not res_clean.is_error and not res_extra.is_error
            assert res_extra.structured_content == res_clean.structured_content

    asyncio.run(_run())
    assert (ws_extra / LEDGER_NAME).read_bytes() == (ws_clean / LEDGER_NAME).read_bytes()
    entry = json.loads((ws_extra / LEDGER_NAME).read_text(encoding="utf-8").splitlines()[0])
    assert entry["ts"] == "2026-07-01T10:00:01.123456Z"


def test_build_server_refuses_wrong_session_and_clock_types(tmp_path: Path) -> None:
    """R12: build_server refuses non-Session session and non-callable clock arguments."""
    ws = tmp_path / "ws_bad_build"
    ws.mkdir()
    session = open_session(str(ws), None)

    for bad_session in (None, str(ws), open_workspace(ws), default_policy(), 123):
        with pytest.raises(ValueError):
            build_server(bad_session)  # type: ignore[arg-type]

    for bad_clock in ("now", 123, True, _AT_DECLARE):
        with pytest.raises(ValueError):
            build_server(session, clock=bad_clock)  # type: ignore[arg-type]


def test_installed_command_over_stdio_and_main_error_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12: honua-fire-mcp works over stdio subprocess and main refuses invalid workspaces."""
    matches = [
        ep
        for ep in importlib.metadata.entry_points(group="console_scripts")
        if ep.name == "honua-fire-mcp"
    ]
    assert len(matches) == 1
    assert matches[0].value == "honua_fire.mcp:main"

    ws = tmp_path / "ws_stdio"
    _build_study(ws, fitted=False)
    pol = write_example_policy(tmp_path / "stdio_policy.json")
    params = mcp.StdioServerParameters(
        command=sys.executable,
        args=["-m", matches[0].module, "--workspace", str(ws), "--policy", str(pol)],
    )

    async def _run_stdio() -> None:
        async with Client(params) as client:
            listed = await client.list_tools()
            assert [tool.name for tool in listed.tools] == list(TOOLS) + list(EXTRA_TOOLS)

            refused = await client.call_tool(
                "evaluate",
                {
                    "contract": "contract.json",
                    "record": "record.json",
                    "predictions": "preds.parquet",
                    "enrolment": "enrolment.parquet",
                    "truth": "truth.parquet",
                },
            )
            assert refused.is_error
            err_doc = _parse_trailing_error(_result_text(refused))
            assert err_doc["error"] == "LedgerError"

            ok = await client.call_tool("declare", {"contract": "contract.json"})
            assert not ok.is_error and ok.structured_content is not None
            assert ok.structured_content["step"] == "declare"
            assert len(ok.structured_content["contract_digest"]) == 64

    asyncio.run(_run_stdio())
    assert (ws / LEDGER_NAME).is_file()

    # main with a missing workspace returns 1, writes canonical JSON to stderr, and starts nothing
    called = False

    def _fail_if_built(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("server must not start when open_session fails")

    monkeypatch.setattr("honua_fire.mcp.build_server", _fail_if_built)
    code = main(["--workspace", str(tmp_path / "not_a_folder")])
    captured = capsys.readouterr()
    assert code == 1
    assert called is False
    assert captured.out == ""
    err_json = json.loads(captured.err)
    assert captured.err == canonical_json(err_json) + "\n"
    assert err_json["error"] == "ValueError" and err_json["message"]

    # main with missing policy file (OSError) also returns 1 without starting a server
    code = main(["--workspace", str(ws), "--policy", str(tmp_path / "no_policy.json")])
    captured = capsys.readouterr()
    assert code == 1
    assert called is False
    assert captured.out == ""
    err_json = json.loads(captured.err)
    assert captured.err == canonical_json(err_json) + "\n"
    assert err_json["error"] == "FileNotFoundError" and err_json["message"]

    # Bad flags raise SystemExit(2); --help raises SystemExit(0); bad argv raises ValueError
    for bad_argv in (["--unknown"], ["--work", str(ws)], ["extra"]):
        with pytest.raises(SystemExit) as exc_info:
            main(bad_argv)
        assert exc_info.value.code == 2
        capsys.readouterr()
    with pytest.raises(SystemExit) as help_info:
        main(["--help"])
    assert help_info.value.code == 0
    capsys.readouterr()
    with pytest.raises(ValueError):
        main("--workspace .")  # type: ignore[arg-type]


def test_main_uses_stdio_transport_and_honors_outside_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12: main passes outside policy to the server session and runs stdio transport."""
    ws = tmp_path / "ws_main_pol"
    _build_study(ws, fitted=False, plan_model_card="corrdiff_us_gefs_hrrr")
    pol_path = tmp_path / "outside_policy.json"
    _write_json(
        pol_path,
        {
            "licences_allowed": ["noaa-nodd", "nvidia-ai-foundation-models-community"],
            "network_hosts": [],
            "spend_cap_usd": 0.0,
        },
    )

    seen_transport: list[str] = []
    seen_server: list[Any] = []
    real_build_server = build_server

    def _capture_server(session: steps.Session, **kwargs: Any) -> Any:
        srv = real_build_server(session, **kwargs)
        seen_server.append((srv, session))

        def _fake_run(transport: str = "stdio") -> None:
            seen_transport.append(transport)

        monkeypatch.setattr(srv, "run", _fake_run)
        return srv

    monkeypatch.setattr("honua_fire.mcp.build_server", _capture_server)
    assert main(["--workspace", str(ws), "--policy", str(pol_path)]) == 0
    assert seen_transport == ["stdio"]
    assert len(seen_server) == 1
    srv, sess = seen_server[0]
    assert "nvidia-ai-foundation-models-community" in sess.policy.licences_allowed

    async def _run() -> None:
        async with Client(srv) as client:
            res = await client.call_tool(
                "check_fit", {"contract": "contract.json", "plan": "plan.json"}
            )
            assert not res.is_error and res.structured_content is not None
            assert all(c["status"] == "PASS" for c in res.structured_content["checks"])

    asyncio.run(_run())


def test_importing_all_other_package_modules_never_imports_mcp() -> None:
    """R12: importing every package module except mcp.py leaves mcp absent from sys.modules."""
    script = (
        "import importlib, pathlib, sys, honua_fire\n"
        "pkg_root = pathlib.Path(honua_fire.__file__).parent\n"
        "for path in sorted(pkg_root.rglob('*.py')):\n"
        "    rel = path.relative_to(pkg_root)\n"
        "    if rel.as_posix() == 'mcp.py':\n"
        "        continue\n"
        "    parts = list(rel.with_suffix('').parts)\n"
        "    if parts[-1] == '__init__':\n"
        "        parts = parts[:-1]\n"
        "    mod_name = '.'.join(['honua_fire', *parts])\n"
        "    importlib.import_module(mod_name)\n"
        "leaked = sorted(m for m in sys.modules if m == 'mcp' or m.startswith('mcp.'))\n"
        "assert not leaked, f'mcp imported by core modules: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def _example_candidate_doc(reg_dir: Path, *, sources: list[str] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "honua.fire.candidates.v1",
        "proposed_at": "2026-12-19",
        "proposed_by": "agent:tester",
        "candidates": [
            {
                "id": "gap-radiation",
                "question": "Does radiation adjustment reduce afternoon fuel moisture error?",
                "basis": "gap",
                "grew_from": ["fuel-moisture/gaps/example-2017-not-opened"],
                "sources": ["feds"] if sources is None else sources,
                "truth": "FEDS satellite fire perimeters",
                "prior_work": {
                    "register_digest": register_digest(reg_dir),
                    "register_version": 2,
                    "parts": [
                        {
                            "part": "main effect",
                            "verdict": "not_found",
                            "entries": [],
                            "note": "",
                        }
                    ],
                    "search": {
                        "searched_at": "2026-12-19",
                        "queries": ["ten-hour fuel moisture radiation"],
                        "searched_by": "agent:reader",
                    },
                },
                "status": "survivor",
                "rank": 1,
                "referee": "agent:referee",
                "note": "",
            }
        ],
    }


def test_mcp_propose_sources_match_cli_and_record_attempts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R12: MCP propose and sources match CLI payloads, log candidates, and record attempts."""
    reg_dir = Path(__file__).parent / "standard" / "register_example"
    ws_mcp = tmp_path / "ws_mcp"
    ws_cli = tmp_path / "ws_cli"
    ws_mcp.mkdir()
    ws_cli.mkdir()
    pol_path = tmp_path / "pol_reg.json"
    _write_json(
        pol_path,
        {
            "licences_allowed": ["cc-by-4.0", "noaa-nodd"],
            "network_hosts": [],
            "spend_cap_usd": 0.0,
            "register_dir": str(reg_dir.resolve()),
        },
    )
    ok_doc = _example_candidate_doc(reg_dir)
    flag_doc = _example_candidate_doc(reg_dir, sources=["missing_card"])
    bad_doc = {**ok_doc, "candidates": []}
    for ws in (ws_mcp, ws_cli):
        _write_json(ws / "ok.json", ok_doc)
        _write_json(ws / "flag.json", flag_doc)
        _write_json(ws / "bad.json", bad_doc)

    sess_mcp = open_session(str(ws_mcp), str(pol_path))
    server = build_server(sess_mcp, clock=lambda: _AT_DECLARE)

    cli_ok = cli_main(
        ["--workspace", str(ws_cli), "--policy", str(pol_path), "propose", "ok.json"],
        clock=lambda: _AT_DECLARE,
    )
    cli_ok_out = json.loads(capsys.readouterr().out)
    assert cli_ok == 0

    cli_flag = cli_main(
        ["--workspace", str(ws_cli), "--policy", str(pol_path), "propose", "flag.json"],
        clock=lambda: _AT_DECLARE,
    )
    cli_flag_out = json.loads(capsys.readouterr().out)
    assert cli_flag == 3

    cli_src = cli_main(
        ["--workspace", str(ws_cli), "--policy", str(pol_path), "sources"],
        clock=lambda: _AT_DECLARE,
    )
    cli_src_out = json.loads(capsys.readouterr().out)
    assert cli_src == 0

    async def _run() -> None:
        async with Client(server) as client:
            res_ok = await client.call_tool("propose", {"candidates": "ok.json"})
            assert not res_ok.is_error and res_ok.structured_content == cli_ok_out

            res_flag = await client.call_tool("propose", {"candidates": "flag.json"})
            assert not res_flag.is_error and res_flag.structured_content == cli_flag_out

            res_bad = await client.call_tool("propose", {"candidates": "bad.json"})
            assert res_bad.is_error
            err_doc = _parse_trailing_error(_result_text(res_bad))
            assert err_doc["error"] == "ValidationError"

            with pytest.raises(ToolError):
                await server.call_tool("propose", {"candidates": "bad.json"})

            res_src = await client.call_tool("sources", {})
            assert not res_src.is_error and res_src.structured_content is not None
            assert res_src.structured_content == cli_src_out
            assert len(res_src.structured_content["sources"]) == 9
            ids = [c["id"] for c in res_src.structured_content["sources"]]
            assert ids == sorted(ids) and "feds" in ids and "gem15" in ids and "nifc_wfigs" in ids
            cards_out = res_src.structured_content["sources"]
            assert all(list(c.keys())[-1] == "allowed" for c in cards_out)
            assert any(c["allowed"] is True for c in cards_out)
            assert any(c["allowed"] is False for c in cards_out)

    asyncio.run(_run())
    assert not (ws_mcp / LEDGER_NAME).exists()
    assert len(read_candidates(sess_mcp.workspace)) == 2
    attempts = read_attempts(sess_mcp.workspace)
    assert [(a.surface, a.step, a.result) for a in attempts] == [
        ("mcp", "propose", "ok"),
        ("mcp", "propose", "flagged"),
        ("mcp", "propose", "refused"),
        ("mcp", "propose", "refused"),
        ("mcp", "sources", "ok"),
    ]
    assert attempts[1].findings == 1


def test_mcp_studies_and_propose_with_studies_index(tmp_path: Path) -> None:
    """R1: MCP studies and propose enforce studies_file digest, stale flag, and missing file."""
    from honua_fire.candidates import STUDIES_SCHEMA, PastStudy, StudyIndex, studies_digest
    from honua_fire.mcp import _run_propose

    reg_dir = Path(__file__).parent / "standard" / "register_example"
    idx = StudyIndex(
        schema_version=STUDIES_SCHEMA,
        studies=(
            PastStudy(
                id="past-study",
                question="Earlier question?",
                finished="2026-11-01",
                outcome="Inconclusive.",
            ),
        ),
    )
    digest = studies_digest(idx)
    studies_path = tmp_path / "studies.json"
    _write_json(studies_path, idx.model_dump(mode="json"))

    ws = tmp_path / "ws_studies"
    ws.mkdir()
    pol_none = tmp_path / "pol_none.json"
    pol_ok = tmp_path / "pol_ok.json"
    pol_miss = tmp_path / "pol_miss.json"
    base_pol = {"licences_allowed": ["cc-by-4.0"], "network_hosts": [], "spend_cap_usd": 0.0,
                "register_dir": str(reg_dir.resolve())}
    _write_json(pol_none, base_pol)
    _write_json(pol_ok, {**base_pol, "studies_file": str(studies_path)})
    _write_json(pol_miss, {**base_pol, "studies_file": str(tmp_path / "missing.json")})

    ok_doc = {**_example_candidate_doc(reg_dir), "studies_digest": digest}
    stale_doc = {**_example_candidate_doc(reg_dir), "studies_digest": "0" * 64}
    _write_json(ws / "ok.json", ok_doc)
    _write_json(ws / "stale.json", stale_doc)

    sess_none = open_session(str(ws), str(pol_none))
    sess_ok = open_session(str(ws), str(pol_ok))
    sess_miss = open_session(str(ws), str(pol_miss))

    _, stale_outcome = _run_propose(sess_ok, "stale.json")
    assert len(stale_outcome.findings) == 1
    assert stale_outcome.findings[0].line == 1
    assert stale_outcome.findings[0].text == "C-STUDIES:*"

    async def _run() -> None:
        async with Client(build_server(sess_none, clock=lambda: _AT_DECLARE)) as c_none:
            res = await c_none.call_tool("studies", {})
            assert not res.is_error
            assert res.structured_content == {"step": "studies", "digest": None, "studies": []}
        async with Client(build_server(sess_ok, clock=lambda: _AT_DECLARE)) as c_ok:
            res_s = await c_ok.call_tool("studies", {})
            assert not res_s.is_error
            assert res_s.structured_content == {
                "step": "studies",
                "digest": digest,
                "studies": [s.model_dump(mode="json") for s in idx.studies],
            }
            res_ok = await c_ok.call_tool("propose", {"candidates": "ok.json"})
            assert not res_ok.is_error and res_ok.structured_content is not None
            assert res_ok.structured_content["findings"] == []
            res_stale = await c_ok.call_tool("propose", {"candidates": "stale.json"})
            assert not res_stale.is_error and res_stale.structured_content is not None
            assert res_stale.structured_content["findings"] == [
                {"candidate": "*", "code": "C-STUDIES",
                 "message": f"studies digest mismatch: {digest}"}
            ]
        async with Client(build_server(sess_miss, clock=lambda: _AT_DECLARE)) as c_miss:
            res_m = await c_miss.call_tool("propose", {"candidates": "ok.json"})
            assert res_m.is_error
            assert _parse_trailing_error(_result_text(res_m))["error"] == "FileNotFoundError"

    asyncio.run(_run())
    assert len(read_candidates(sess_ok.workspace)) == 3
    attempts = read_attempts(sess_ok.workspace)
    assert [(a.surface, a.step, a.result) for a in attempts] == [
        ("mcp", "studies", "ok"),
        ("mcp", "studies", "ok"),
        ("mcp", "propose", "ok"),
        ("mcp", "propose", "flagged"),
        ("mcp", "propose", "refused"),
    ]
    assert attempts[3].findings == 1


def test_scenarios_accept_only_tools_not_extra_tools() -> None:
    """R12: scenario steps accept only TOOLS and refuse EXTRA_TOOLS."""
    for name in EXTRA_TOOLS:
        with pytest.raises(ValueError, match="unknown tool"):
            Step(tool=name, arguments={}, expect=Expect())


def test_mcp_hindcast_two_contracts_blind_looks(tmp_path: Path) -> None:
    """R7, R12: v39 hindcast evaluate without truth via MCP writes two look lines and no claim."""
    from honua_fire.ledger import read_ledger

    ws = tmp_path / "ws_hc_mcp"
    ws.mkdir()
    clusters = [f"fire:c{i:02d}" for i in range(7)]
    unit_ids = [f"u:{i}_{j}" for i in range(7) for j in range(2)]
    cluster_ids = [cid for cid in clusters for _ in range(2)]
    vals = [float(10 + i + j) for i in range(7) for j in range(2)]
    enrolment = make_enrolment(
        {
            "unit_id": unit_ids,
            "cluster_id": cluster_ids,
            "valid_at": [_VALID] * len(unit_ids),
            "decide_by": [_ISSUED] * len(unit_ids),
        }
    )

    def _contract(cid: str, decision: Decision) -> Contract:
        return Contract(
            schema_version="honua.fire.contract.v5",
            prior_work=example_prior_work(),
            contract_id=cid,
            study_id="study_hc_mcp",
            question=f"Hindcast question for {cid} on fuel moisture?",
            unit=Entity(namespace="u", description="station hour"),
            cluster=Entity(namespace="fire", description="wildfire episode"),
            arms=Arms(candidate="cand", baseline="base"),
            metric=MetricSpec(name=Metric.MAE, units="pct"),
            decision=decision,
            inference=Inference(alpha=0.05, family_size=2, min_clusters=7, null_shape=Shape.NORMAL),
            timing=Timing(mode=TimingMode.HINDCAST),
            split=Split(
                kind=SplitKind.HOLDOUT,
                scored_clusters_digest=cluster_digest(clusters),
                enrolment_digest=enrolment.digest(),
            ),
            status=Status.CONFIRMATORY,
        )

    c_dir = _contract("c_dir", Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.2))
    c_eq = _contract("c_eq", Decision(rule=Rule.EQUIVALENCE, equivalence_margin=1.5))
    record = RunRecord(
        schema_version="honua.fire.run.v2",
        run_id="run_hc_mcp",
        plan=RunPlan(
            model_card=None,
            model_inputs=(),
            input_sources=("gfs",),
            variables=(),
            area=None,
            lead_hours=(),
            valid_from=_VALID,
            valid_to=_VALID,
        ),
        started_at=_DATA_TO,
        finished_at=_ISSUED,
        code_version="0.1.0",
        code_digest=_HEX_A,
        weights_sha256=None,
        weights_licence=None,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=tuple(clusters), fitted_on=(), labels_until=None),),
        inputs=(
            InputUse(
                source="gfs",
                data_from=_DATA_FROM,
                data_to=_DATA_TO,
                latest_offset_hours=-6.0,
                digest=_HEX_B,
            ),
        ),
        seed=7,
        device="cpu",
        synthetic=False,
        cost=None,
    )
    preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [_VALID] * (2 * len(unit_ids)),
            "prediction": [v + 0.1 for v in vals] + [v + 1.0 for v in vals],
        },
        units="pct",
        synthetic=False,
        run_id="run_hc_mcp",
    )
    _write_json(ws / "c_dir.json", c_dir.model_dump(mode="json"))
    _write_json(ws / "c_eq.json", c_eq.model_dump(mode="json"))
    _write_json(ws / "record.json", record.model_dump(mode="json"))
    write_predictions(preds, ws / "predictions.parquet")
    write_enrolment(enrolment, ws / "enrolment.parquet")

    pol = write_example_policy(tmp_path / "policy.json")
    sess = open_session(str(ws), str(pol))

    async def _run() -> None:
        async with Client(build_server(sess, clock=lambda: _AT_DECLARE)) as client:
            for fname in ("c_dir.json", "c_eq.json"):
                res_d = await client.call_tool("declare", {"contract": fname})
                assert not res_d.is_error
            for fname, contract in (("c_dir.json", c_dir), ("c_eq.json", c_eq)):
                res = await client.call_tool(
                    "evaluate",
                    {
                        "contract": fname,
                        "record": "record.json",
                        "predictions": "predictions.parquet",
                        "enrolment": "enrolment.parquet",
                    },
                )
                assert not res.is_error and res.structured_content is not None
                body = res.structured_content
                assert body["contract_digest"] == contract.digest()
                assert body["claim"] is None
                assert body["in_ledger"] is True
                assert all(chk["status"] != "FAIL" for chk in body["checks"])

    asyncio.run(_run())
    entries = read_ledger(ws / LEDGER_NAME)
    looks = [e for e in entries if e.kind == "look"]
    assert len(looks) == 2
    assert all(e.payload["truth_digest"] is None for e in looks)
    assert [e for e in entries if e.kind == "result"] == []
