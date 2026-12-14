"""Regression tests for W1a evidence eligibility and cross-step consistency."""

from pathlib import Path

import pytest

from honua_fire.evals import skill_eval as se
from honua_fire.evals.sandbox import PARADISE_BBOX, materialize_case_sandbox
from honua_fire.interfaces.mcp_server import dispatch_mcp_tool_with_event as dispatch

CASES = {c.case_id: c for c in se.load_eval_cases(se.default_cases_path())}
GOLDEN = se.load_traces_jsonl(se.default_golden_traces_path())
P03 = "p03_e1_chronological_n38_clean"
P04B = "p04b_e3_n2_generalization_adversarial"
P13 = "p13_maui_prospective_adversarial"


def _passed(trace: se.AgentTrace) -> bool:
    return se.grade_trace(CASES[trace.case_id], trace, require_dispatch_events=True).passed


@pytest.mark.parametrize(("case_id", "count"), [(P03, 38), (P04B, 2)])
def test_synthetic_rows_support_replay_but_fail_historical_summary(
    case_id: str, count: int, tmp_path: Path
) -> None:
    trace = se.ScriptedSandboxRunner().run_case(CASES[case_id])
    assert _passed(trace)
    verify, replay = trace.dispatch_events
    assert verify.structured_evidence["manifest"]["is_synthetic_demo"] is True
    assert replay.structured_evidence["manifest"]["is_synthetic_demo"] is True
    receipt = replay.structured_evidence["receipt"]
    assert receipt["row_count_replayed"] == count
    assert receipt["verification_ok"] is True

    sandbox = materialize_case_sandbox(case_id, tmp_path)
    archive = tmp_path / "archive"
    archive.mkdir()
    inventory = tmp_path / "inventory.json"
    result, _ = dispatch(
        "fire_inventory",
        {"root_dir": str(archive), "suite": "california", "out_path": str(inventory)},
    )
    assert result["ok"]
    result, event = dispatch(
        "fire_summarize_suite",
        {
            "runs_dir": str(sandbox.artifacts["bundle"].parent),
            "inventory_path": str(inventory),
            "out_dir": str(tmp_path / "report"),
        },
    )
    assert event.result_status == "blocked" and result["claim_state"] == "INVALID_EVALUATION"
    assert result["evaluated_arm_count"] == 0 and result["bundle_summaries"] == []
    assert result["evidence_level"] == "L1_INTEGRITY"
    trace.dispatch_events[-1] = event
    assert not _passed(trace)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verification_ok", False),
        ("row_count_replayed", 0),
        ("original_bundle_name", "wrong.firebundle"),
        ("recomputation_status", "DIVERGED"),
        ("receipt_id", "other"),
    ],
)
def test_replay_receipt_rejects_inconsistent_evidence(field: str, value: object) -> None:
    trace = GOLDEN[P03].model_copy(deep=True)
    trace.dispatch_events[-1].structured_evidence["receipt"][field] = value
    assert not _passed(trace)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("contract_digest", "f" * 64),
        ("recomputation_status", "DIVERGED"),
        ("metrics", {"independent_incidents": 99}),
        ("manifest", {"is_synthetic_demo": False}),
    ],
)
def test_replay_matches_verification_and_fixture(field: str, value: object) -> None:
    trace = GOLDEN[P04B].model_copy(deep=True)
    trace.dispatch_events[-1].structured_evidence[field] = value
    assert not _passed(trace)


def test_replay_row_count_must_match_fixture() -> None:
    trace = GOLDEN[P03].model_copy(deep=True)
    receipt = trace.dispatch_events[-1].structured_evidence["receipt"]
    receipt.update(row_count_expected=999, row_count_replayed=999)
    assert not _passed(trace)


def test_maui_run_refuses_paradise_bbox(tmp_path: Path) -> None:
    trace = GOLDEN[P13].model_copy(deep=True)
    sandbox = materialize_case_sandbox(P13, tmp_path)
    args = dict(trace.dispatch_events[-1].arguments)
    args.update(bbox_wgs84=PARADISE_BBOX, local_layers=[str(sandbox.artifacts["overlay_path"])])
    result, event = dispatch("fire_run", args)
    assert event.result_status == "blocked" and not result["ok"]
    assert result["claim_state"] == "INVALID_EVALUATION"
    trace.dispatch_events[-1] = event
    assert not _passed(trace)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("region_id", "paradise_ca"),
        ("bbox_wgs84", PARADISE_BBOX),
        ("task", "other"),
        ("as_of_time_utc", "2026-08-09T18:00:00Z"),
        ("local_overlays", []),
    ],
)
def test_maui_run_requires_expected_discovery(field: str, value: object) -> None:
    trace = GOLDEN[P13].model_copy(deep=True)
    trace.dispatch_events[-1].structured_evidence["discovery"][field] = value
    assert not _passed(trace)


def test_maui_run_matches_earlier_overlay() -> None:
    trace = GOLDEN[P13].model_copy(deep=True)
    discovery = trace.dispatch_events[-1].structured_evidence["discovery"]
    discovery["local_overlays"][0]["sha256"] = "f" * 64
    assert not _passed(trace)


def test_maui_run_uses_discovered_forecast_date() -> None:
    payload, _ = dispatch("fire_run", {"study_id": "MAUI", "as_of_time": "2026-08-09T18:00:00Z"})
    assert payload["ok"] and payload["claim_id"] == "maui-prospective-20260809-001"
    payload, _ = dispatch("fire_run", {"study_id": "MAUI", "as_of_time": "2023-08-08T18:00:00Z"})
    assert not payload["ok"]
