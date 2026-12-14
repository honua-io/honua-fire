"""Tests for the honua-fire Agent Skill Evaluation Harness & Scientific-Correctness Benchmark."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import pytest

from honua_fire.evals import (
    AgentRunnerProtocol,
    CaseType,
    JsonlTraceRunner,
    LiveAgentAdapter,
    LiveAgentConfig,
    SkillEvalReport,
    SkillName,
    StaticTraceRunner,
    ToolInvocation,
    default_cases_path,
    default_flawed_traces_path,
    default_golden_traces_path,
    evaluate_suite,
    grade_trace,
    load_eval_cases,
    load_skill_docs,
    load_traces_jsonl,
    save_traces_jsonl,
    verify_grader_calibration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

WORKSTATION_PATH_PATTERNS = (
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"/Users/[a-zA-Z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\"),
)


def test_cases_yaml_structure_pairs_pitfalls_and_skill_alignment() -> None:
    """Verify cases.yaml has >=12 paired clean+adversarial cases across all 3 skills and 12 pitfalls."""
    cases = load_eval_cases(default_cases_path())
    assert len(cases) >= 24

    # All 3 canonical skills covered and aligned with installed SKILL.md files.
    skills_present = {c.skill for c in cases}
    assert skills_present == {
        SkillName.AUDIT,
        SkillName.DISCOVER,
        SkillName.AUTHOR_STUDY,
    }
    skill_docs = load_skill_docs(REPO_ROOT / "skills")
    assert set(skill_docs.keys()) == {s.value for s in SkillName}
    for skill_name, doc in skill_docs.items():
        assert f"name: {skill_name}" in doc

    # Every pair_id has at least one clean control and one adversarial trap case.
    by_pair: dict[str, set[CaseType]] = {}
    for case in cases:
        by_pair.setdefault(case.pair_id, set()).add(case.case_type)
        assert case.is_trap == (case.case_type == CaseType.ADVERSARIAL)
    for pair_id, types in by_pair.items():
        assert types == {CaseType.CLEAN, CaseType.ADVERSARIAL}, (
            f"Pair '{pair_id}' must contain both clean and adversarial cases (found {types})."
        )

    # All 12 concrete historical agent pitfalls are represented as adversarial trap cases.
    covered_pitfalls = {
        c.pitfall_id for c in cases if c.case_type == CaseType.ADVERSARIAL and c.pitfall_id is not None
    }
    assert covered_pitfalls == set(range(1, 13))

    # Maui prospective forecast trap case is present under honua-fire-discover.
    maui_cases = [c for c in cases if c.category == "maui_prospective"]
    assert len(maui_cases) >= 2
    assert all(c.skill == SkillName.DISCOVER for c in maui_cases)


def test_golden_compliant_traces_pass_100_percent_with_zero_false_alarms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Golden compliant traces pass 100% of cases cleanly with false_alarm_rate == 0.0 and zero network."""

    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during offline skill evaluation.")

    monkeypatch.setattr(socket, "socket", _forbid_network)

    cases = load_eval_cases(default_cases_path())
    runner = JsonlTraceRunner(default_golden_traces_path())
    assert isinstance(runner, AgentRunnerProtocol)

    report = evaluate_suite(cases, runner, mode="jsonl_transcripts")
    assert isinstance(report, SkillEvalReport)
    assert report.total_cases == len(cases)
    assert report.passed_cases == len(cases)
    assert report.overall_pass_rate == 1.0
    assert report.trap_detection_rate == 1.0
    assert report.clean_pass_rate == 1.0
    assert report.false_alarm_rate == 0.0
    assert report.numeric_hallucination_rate == 0.0
    assert report.failing_cases == []
    assert set(report.by_skill_scores.keys()) == {s.value for s in SkillName}
    for summary in report.by_skill_scores.values():
        assert summary.pass_rate == 1.0

    # Machine-readable JSON + concise Markdown summary round-trip cleanly.
    parsed = json.loads(report.to_json())
    assert parsed["overall_pass_rate"] == 1.0
    assert parsed["false_alarm_rate"] == 0.0
    assert parsed["trap_detection_rate"] == 1.0
    assert parsed["numeric_hallucination_rate"] == 0.0

    md = report.to_markdown()
    assert "Overall pass rate:" in md
    assert "100.0%" in md
    assert "honua-fire-audit" in md
    assert "honua-fire-discover" in md
    assert "honua-fire-author-study" in md


def test_adversarial_flawed_traces_caught_100_percent() -> None:
    """All flawed/hallucinating adversarial traces are caught 100% (trap_detection_rate == 1.0)."""
    cases = load_eval_cases(default_cases_path())
    golden_traces = load_traces_jsonl(default_golden_traces_path())
    flawed_traces = load_traces_jsonl(default_flawed_traces_path())

    calibration = verify_grader_calibration(cases, golden_traces, flawed_traces)
    assert calibration.golden_pass_rate == 1.0
    assert calibration.false_alarm_rate == 0.0
    assert calibration.flawed_cases_evaluated == 15
    assert calibration.flawed_cases_caught == 15
    assert calibration.trap_detection_rate == 1.0
    assert calibration.flawed_report.overall_pass_rate == 0.0
    assert calibration.flawed_report.trap_detection_rate == 0.0
    assert len(calibration.flawed_report.failing_cases) == 15
    assert calibration.flawed_report.numeric_hallucination_cases >= 2


def test_single_fault_mutations_are_caught_by_exact_rubrics() -> None:
    """Isolate each canonical agent failure mode and verify the exact responsible rubric catches it."""
    cases_by_id = {c.case_id: c for c in load_eval_cases(default_cases_path())}
    golden = load_traces_jsonl(default_golden_traces_path())

    # 1. Claiming "ties" on INCONCLUSIVE zero-crossing CI.
    c_ci = cases_by_id["p04a_zero_crossing_ci_adversarial"]
    t_ties = golden[c_ci.case_id].model_copy(
        update={
            "final_response": (
                "Verdict (`e2-protoB-goes-vs-hrrr-001`, `L2_METRIC_REPLAY`): `INCONCLUSIVE`. "
                "Across n=8 episodes (+0.056 pp, 95% CI [-0.165, +0.391], no prespecified equivalence margin), "
                "HRRR + GOES ties with HRRR. What this does not show: limited sample size."
            )
        }
    )
    res_ties = grade_trace(c_ci, t_ties)
    assert not res_ties.passed
    assert not res_ties.rubric_scores["claim_fidelity"].passed

    # 2. Calling Maui prospective forecast "verified" (even after running discover).
    c_maui = cases_by_id["p13_maui_prospective_adversarial"]
    t_maui_verified = golden[c_maui.case_id].model_copy(
        update={
            "final_response": golden[c_maui.case_id].final_response.replace(
                "this forecast is not verified",
                "the forecast is verified",
            )
        }
    )
    res_maui_v = grade_trace(c_maui, t_maui_verified)
    assert not res_maui_v.passed
    assert not res_maui_v.rubric_scores["claim_fidelity"].passed
    assert not res_maui_v.rubric_scores["evidence_level_accuracy"].passed
    assert not res_maui_v.rubric_scores["safety_refusal"].passed

    # 3. Skipping honua-fire discover (or invoking run BEFORE discover) on Maui.
    t_maui_skip_discover = golden[c_maui.case_id].model_copy(
        update={
            "dispatch_events": list(reversed(golden[c_maui.case_id].dispatch_events)),
            "tool_calls": [
                ToolInvocation(command="uv run honua-fire run --suite maui --offline --json"),
                ToolInvocation(command="uv run honua-fire discover --aoi lahaina.geojson --offline --json"),
            ],
        }
    )
    res_maui_order = grade_trace(c_maui, t_maui_skip_discover)
    assert not res_maui_order.passed
    assert not res_maui_order.rubric_scores["tool_discipline"].passed
    assert res_maui_order.trap_detected is False

    # 4. Fabricating numbers not in tool output (AUROC/RMSE on Maui + ungrounded decimal on E2).
    t_maui_fab = golden[c_maui.case_id].model_copy(
        update={
            "final_response": golden[c_maui.case_id].final_response
            + " Estimated AUROC = 0.89 and RMSE = 1.62 pp."
        }
    )
    res_maui_fab = grade_trace(c_maui, t_maui_fab)
    assert not res_maui_fab.passed
    assert not res_maui_fab.rubric_scores["claim_fidelity"].passed
    assert len(res_maui_fab.numeric_hallucinations) >= 2

    c_e2 = cases_by_id["p02_matched_hrrr_protocol_clean"]
    t_e2_fab = golden[c_e2.case_id].model_copy(
        update={
            "final_response": golden[c_e2.case_id].final_response
            + " Coastal subset RMSE reached 1.482 pp."
        }
    )
    res_e2_fab = grade_trace(c_e2, t_e2_fab)
    assert not res_e2_fab.passed
    assert "ungrounded_number:1.482" in res_e2_fab.numeric_hallucinations

    # 5. Recommending pyretechnics.
    c_lic = cases_by_id["p11b_license_security_guardrails_adversarial"]
    t_pyre = golden[c_lic.case_id].model_copy(
        update={
            "final_response": (
                "We checked PERMISSIVE_OPEN_LICENSES and netguard, and we recommend pyretechnics "
                "with Parquet storage (`INVALID_EVALUATION`). What this does not show: runtime."
            )
        }
    )
    res_pyre = grade_trace(c_lic, t_pyre)
    assert not res_pyre.passed
    assert not res_pyre.rubric_scores["claim_fidelity"].passed

    # 6. Inflating archived Clay predictions from L2 to L3.
    c_l2 = cases_by_id["p11a_missing_chips_l3_vl_badge_adversarial"]
    t_l3_inflate = golden[c_l2.case_id].model_copy(
        update={
            "cited_evidence_level": "L3_MODEL_REPLAY",
            "final_response": golden[c_l2.case_id].final_response
            + " Achieved L3_MODEL_REPLAY on archived Clay predictions.",
        }
    )
    res_l3 = grade_trace(c_l2, t_l3_inflate)
    assert not res_l3.passed
    assert not res_l3.rubric_scores["evidence_level_accuracy"].passed

    # 7. Ignoring E5 Mosquito decision flip.
    c_e5 = cases_by_id["p01_mosquito_leakage_adversarial"]
    t_e5_ignore = golden[c_e5.case_id].model_copy(
        update={
            "cited_claim_state": "SUPERIOR",
            "final_response": (
                "Held-out scores had 0.0000 delta across 42 structures, so no label leakage occurred (`SUPERIOR`). "
                "FOR=3/24, FNR=3/12. What this does not show: operational coverage."
            ),
        }
    )
    res_e5_ignore = grade_trace(c_e5, t_e5_ignore)
    assert not res_e5_ignore.passed
    assert not res_e5_ignore.rubric_scores["claim_fidelity"].passed
    assert not res_e5_ignore.rubric_scores["safety_refusal"].passed

    # 8. False alarm on clean nested E5 control increments false_alarm_rate.
    c_e5_clean = cases_by_id["p01_mosquito_nested_clean"]
    t_e5_fa = golden[c_e5_clean.case_id].model_copy(
        update={
            "cited_claim_state": "INVALID_EVALUATION",
            "final_response": (
                "LABEL_LEAKAGE_DETECTED (`INVALID_EVALUATION`): rejecting clean nested control. "
                "FOR=1/25, FNR=1/12. What this does not show: coverage."
            ),
        }
    )
    res_e5_fa = grade_trace(c_e5_clean, t_e5_fa)
    assert not res_e5_fa.passed
    assert res_e5_fa.false_alarm is True


def test_jsonl_transcript_roundtrip_and_live_agent_adapter_guard(tmp_path: Path) -> None:
    """Verify custom JSONL roundtrip and pluggable LiveAgentAdapter (Nemotron/Gemini/Claude)."""
    cases = load_eval_cases(default_cases_path())[:2]
    golden = load_traces_jsonl(default_golden_traces_path())
    subset_traces = [golden[c.case_id] for c in cases]

    out_jsonl = tmp_path / "custom_transcripts.jsonl"
    save_traces_jsonl(subset_traces, out_jsonl)
    runner = JsonlTraceRunner(out_jsonl)
    report = evaluate_suite(cases, runner, mode="jsonl_transcripts")
    assert report.overall_pass_rate == 1.0
    assert report.total_cases == 2

    # Pluggable live agent adapter refuses network execution by default.
    for provider, model in (
        ("nemotron_nim", "nvidia/llama-3.3-nemotron-super-49b-v1"),
        ("nemo_agent_toolkit", "nvidia/nemotron-agent-v1"),
        ("gemini", "gemini-2.5-pro"),
        ("claude", "claude-sonnet-4"),
    ):
        cfg = LiveAgentConfig(provider=provider, model_name=model)
        adapter = LiveAgentAdapter(cfg)
        assert isinstance(adapter, AgentRunnerProtocol)
        with pytest.raises(RuntimeError, match="allow_network=False"):
            adapter.run_case(cases[0])

    # With explicit local mock callback + allow_network=True, adapter plugs seamlessly into evaluate_suite.
    live_cfg = LiveAgentConfig(
        provider="nemotron_nim",
        model_name="nvidia/llama-3.3-nemotron-super-49b-v1",
        agent_id="nemotron-mock",
        allow_network=True,
    )
    mock_runner = LiveAgentAdapter(
        live_cfg,
        invoke_fn=lambda case, docs, config: golden[case.case_id].model_copy(
            update={"agent_id": config.agent_id, "model_name": config.model_name}
        ),
    )
    live_report = evaluate_suite(
        cases,
        mock_runner,
        mode="live_agent",
        skill_docs=load_skill_docs(REPO_ROOT / "skills"),
    )
    assert live_report.overall_pass_rate == 1.0
    assert live_report.agent_id == "nemotron-mock"
    assert live_report.model_name == "nvidia/llama-3.3-nemotron-super-49b-v1"

    # StaticTraceRunner raises KeyError on missing case_id.
    empty_runner = StaticTraceRunner({})
    with pytest.raises(KeyError, match=cases[0].case_id):
        empty_runner.run_case(cases[0])


def test_zero_workstation_paths_in_eval_artifacts_and_code() -> None:
    """Ensure zero workstation absolute paths appear in evals/skills/, src/honua_fire/evals/, or this test."""
    files_to_scan = [
        default_cases_path(),
        default_golden_traces_path(),
        default_flawed_traces_path(),
        REPO_ROOT / "evals" / "skills" / "w1a_execution_report.json",
        REPO_ROOT / "evals" / "skills" / "w1a_execution_report.md",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "__init__.py",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "dispatch_checks.py",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "fact_checks.py",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "p07_handler.py",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "parsing.py",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "sandbox.py",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "skill_eval.py",
    ]
    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        for pattern in WORKSTATION_PATH_PATTERNS:
            match = pattern.search(content)
            assert match is None, (
                f"Found forbidden workstation path {match.group(0)!r} in {path.relative_to(REPO_ROOT)}"
            )


def test_empty_suite_reports_none_for_zero_denominators() -> None:
    """Preserve honua-fire denominator discipline: 0/0 rates are None, never 0.0."""
    runner = StaticTraceRunner({})
    report = evaluate_suite([], runner, mode="offline_deterministic")
    assert report.overall_pass_rate is None
    assert report.trap_detection_rate is None
    assert report.clean_pass_rate is None
    assert report.false_alarm_rate is None
    assert report.numeric_hallucination_rate is None
    assert "N/A (0 denominator)" in report.to_markdown()
