"""Tests for M6 Platform Interfaces: Honua GP, OGC API - Processes, MCP Server, and NAT Recipe."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import pytest
import yaml

from honua_fire.bundles import (
    create_firebundle,
    read_firebundle_metadata,
)
from honua_fire.claims import (
    build_claim_record,
    build_claims_document,
    decision_kwargs_from_contract,
)
from honua_fire.contracts import (
    CheckFamily,
    CheckResult,
    CheckStatus,
    ClaimState,
    EvaluationContract,
    EvidenceLevel,
)
from honua_fire.interfaces.honua_gp import (
    EXPERIMENTAL_FORECAST_BANNER,
    PROVENANCE_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    CancellationToken,
    CloudDispatchBlockedError,
    GpResult,
    GpStatus,
    OutputSink,
    create_local_context,
    enforce_cloud_dispatch_policy,
    execute,
)
from honua_fire.interfaces.mcp_server import (
    DispatchEvent,
    DispatchRecorder,
    ExecutionErrorClass,
    dispatch_mcp_tool,
    dispatch_mcp_tool_with_event,
    list_mcp_tools,
)
from honua_fire.interfaces.ogc_processes import (
    OGC_CONFORMANCE_CLASSES,
    execute_process,
    get_process_description,
    list_processes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAUI_BBOX = [-156.71, 20.85, -156.65, 20.91]
PARADISE_BBOX = [-121.66, 39.72, -121.56, 39.80]


@pytest.fixture(autouse=True)
def _block_all_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero network or AWS calls across all M6 tests."""

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network access is strictly prohibited in M6 offline tests.")

    monkeypatch.setattr(socket, "create_connection", _forbid)


# ---------------------------------------------------------------------------
# 1. Honua GP Duck-Typed execute(context) -> GpResult & honua.gp.trace.v1
# ---------------------------------------------------------------------------


def test_honua_gp_duck_typed_execute_emits_trace_v1_provenance_and_geojson(tmp_path: Path) -> None:
    """Independent duck-typed context (not subclassing GpContext) executes cleanly."""

    class _ExternalHarnessLog:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def info(self, message: str) -> None:
            self.messages.append(f"INFO:{message}")

        def warn(self, message: str) -> None:
            self.messages.append(f"WARN:{message}")

    class _ExternalProgress:
        def __init__(self) -> None:
            self.events: list[tuple[float, str]] = []

        def report(self, pct: float, phase: str) -> None:
            self.events.append((pct, phase))

    class _DuckTypedContext:
        def __init__(self, workdir: Path) -> None:
            self.params = {"action": "run", "study_id": "E5_MINI", "faulty": False, "bbox_wgs84": PARADISE_BBOX}
            self.inputs: dict[str, Path] = {}
            self.client = None
            self.output = OutputSink()
            self.progress = _ExternalProgress()
            self.log = _ExternalHarnessLog()
            self.cancellation = CancellationToken()
            self.workdir = workdir
            self.checkpoint = None

    ctx = _DuckTypedContext(tmp_path / "gp_run")
    res = execute(ctx)

    assert isinstance(res, GpResult)
    assert res.status == GpStatus.SUCCEEDED
    assert res.ok is True
    assert ctx.progress.events[-1][0] == 100.0

    art_names = {a.name for a in ctx.output.artifacts}
    assert {"result.json", "map_summary.geojson", "trace.json", "provenance.json"} <= art_names

    trace = json.loads((ctx.workdir / "trace.json").read_text(encoding="utf-8"))
    assert trace["schemaVersion"] == TRACE_SCHEMA_VERSION
    assert trace["processId"] == "honua-fire-run"
    assert len(trace["steps"]) >= 3

    prov = json.loads((ctx.workdir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["schemaVersion"] == PROVENANCE_SCHEMA_VERSION
    assert prov["compute"]["cloudDispatchEnabled"] is False
    assert "map_summary.geojson" in prov["artifacts"]

    result = json.loads((ctx.workdir / "result.json").read_text(encoding="utf-8"))
    geo = json.loads((ctx.workdir / "map_summary.geojson").read_text(encoding="utf-8"))
    assert geo["type"] == "FeatureCollection"
    assert geo["features"][0]["geometry"]["type"] == "Polygon"
    assert geo["properties"]["claim_text"] == result["claim_text"]
    assert geo["properties"]["evidence_level"] == result["evidence_level"]

    # Verbatim match with claims.json inside the emitted bundle
    bundle_meta = read_firebundle_metadata(Path(result["bundle_path"]))
    assert result["claim_text"] == bundle_meta["claims"]["claims"][0]["allowed_wording"]


def test_cloud_dispatch_disabled_by_default_and_requires_explicit_budget(tmp_path: Path) -> None:
    # Default: cloud_dispatch_requested=True with allow_cloud_dispatch=False -> blocked
    with pytest.raises(CloudDispatchBlockedError):
        enforce_cloud_dispatch_policy(cloud_dispatch_requested=True)

    # Enabled without max_cost_usd -> blocked
    with pytest.raises(CloudDispatchBlockedError):
        enforce_cloud_dispatch_policy(cloud_dispatch_requested=True, allow_cloud_dispatch=True, max_cost_usd=None)

    # Non-positive or exceeded budget -> blocked
    with pytest.raises(CloudDispatchBlockedError):
        enforce_cloud_dispatch_policy(cloud_dispatch_requested=True, allow_cloud_dispatch=True, max_cost_usd=0.0)
    with pytest.raises(CloudDispatchBlockedError):
        enforce_cloud_dispatch_policy(
            cloud_dispatch_requested=True,
            allow_cloud_dispatch=True,
            max_cost_usd=5.0,
            estimated_cost_usd=12.5,
        )

    # Explicit positive cap within estimate -> allowed
    ok = enforce_cloud_dispatch_policy(
        cloud_dispatch_requested=True,
        allow_cloud_dispatch=True,
        max_cost_usd=5.0,
        estimated_cost_usd=2.5,
    )
    assert ok["cloud_dispatch_enabled"] is True
    assert ok["max_cost_usd"] == 5.0

    # Through Honua GP execute(context)
    ctx_refused = create_local_context(
        params={"action": "run", "study_id": "E5_MINI", "cloud_dispatch_requested": True},
        workdir=tmp_path / "gp_cloud_refused",
    )
    gp_res = execute(ctx_refused)
    assert gp_res.ok is False
    assert gp_res.message and "disabled by default" in gp_res.message.lower()

    # Through MCP fire_run
    mcp_refused = dispatch_mcp_tool(
        "fire_run",
        {"study_id": "E5_MINI", "cloud_dispatch_requested": True},
    )
    assert mcp_refused["ok"] is False
    assert mcp_refused["failure_state"] == "CLOUD_DISPATCH_BLOCKED"

    mcp_uncapped = dispatch_mcp_tool(
        "fire_run",
        {"study_id": "E5_MINI", "cloud_dispatch_requested": True, "allow_cloud_dispatch": True},
    )
    assert mcp_uncapped["ok"] is False
    assert mcp_uncapped["failure_state"] == "CLOUD_DISPATCH_BLOCKED"


# ---------------------------------------------------------------------------
# 2. OGC API - Processes Part 1 Descriptors & Sync/Async Execution
# ---------------------------------------------------------------------------


def test_ogc_processes_descriptors_and_execution_preserve_core_claims_and_geojson(tmp_path: Path) -> None:
    listing = list_processes(base_url="https://api.honua.example")
    assert listing["conformsTo"] == list(OGC_CONFORMANCE_CLASSES)
    ids = {p["id"] for p in listing["processes"]}
    assert ids == {
        "honua-fire-discover",
        "honua-fire-run",
        "honua-fire-verify",
        "honua-fire-replay",
        "honua-fire-compare",
    }

    for pid in ids:
        desc = get_process_description(pid, base_url="https://api.honua.example")
        assert desc["id"] == pid
        assert "sync-execute" in desc["jobControlOptions"]
        assert "async-execute" in desc["jobControlOptions"]
        assert desc["outputs"]["map_summary"]["schema"]["contentMediaType"] == "application/geo+json"

    with pytest.raises(KeyError):
        get_process_description("nonexistent-process")

    # Execute run (clean) + verify (async mode) via OGC
    run_resp = execute_process(
        "honua-fire-run",
        {"study_id": "E5_MINI", "faulty": False, "bbox_wgs84": PARADISE_BBOX},
        execution_mode="sync",
        workdir=tmp_path / "ogc_run",
    )
    assert run_resp["status"] == "successful"
    assert run_resp["executionMode"] == "sync"
    res_val = run_resp["outputs"]["result"]["value"]
    geo_val = run_resp["outputs"]["map_summary"]["value"]
    assert run_resp["outputs"]["map_summary"]["mediaType"] == "application/geo+json"
    assert geo_val["type"] == "FeatureCollection"
    assert geo_val["properties"]["claim_text"] == res_val["claim_text"]
    assert geo_val["properties"]["evidence_level"] == res_val["evidence_level"]

    verify_resp = execute_process(
        "honua-fire-verify",
        {"bundle_path": res_val["bundle_path"]},
        execution_mode="async",
        workdir=tmp_path / "ogc_verify",
    )
    assert verify_resp["status"] == "successful"
    assert verify_resp["executionMode"] == "async"
    ver_val = verify_resp["outputs"]["result"]["value"]
    assert ver_val["integrity_status"] == "INTACT"
    assert ver_val["claim_text"] == res_val["claim_text"]


# ---------------------------------------------------------------------------
# 3. Typed 8-Tool MCP Server: Exact Claim Fidelity, Failure States, DispatchEvent & Netguard
# ---------------------------------------------------------------------------


def test_mcp_five_tools_preserve_exact_claims_evidence_and_failure_states(tmp_path: Path) -> None:
    tools = list_mcp_tools()
    assert {t["name"] for t in tools} == {
        "fire_discover",
        "fire_run",
        "fire_verify",
        "fire_replay",
        "fire_compare",
        "fire_inventory",
        "fire_challenge",
        "fire_summarize_suite",
    }

    # 1. fire_run clean vs faulty
    clean_res = dispatch_mcp_tool(
        "fire_run",
        {"study_id": "E5_MINI", "faulty": False, "out_dir": str(tmp_path / "mcp_clean")},
    )
    faulty_res = dispatch_mcp_tool(
        "fire_run",
        {"study_id": "E5_MINI", "faulty": True, "out_dir": str(tmp_path / "mcp_faulty")},
    )
    assert clean_res["ok"] is True
    assert faulty_res["ok"] is False
    assert faulty_res["claim_state"] == ClaimState.INVALID_EVALUATION.value
    assert faulty_res["failure_state"] == ClaimState.INVALID_EVALUATION.value
    assert "LABEL_LEAKAGE_DETECTED" in faulty_res["claim_text"] or "g4_leakage" in faulty_res["claim_text"]

    # Exact verbatim claims.json match
    clean_meta = read_firebundle_metadata(Path(clean_res["bundle_path"]))
    faulty_meta = read_firebundle_metadata(Path(faulty_res["bundle_path"]))
    assert clean_res["claim_text"] == clean_meta["claims"]["claims"][0]["allowed_wording"]
    assert faulty_res["claim_text"] == faulty_meta["claims"]["claims"][0]["allowed_wording"]

    # 2. fire_verify intact vs 1-byte tampered
    ver_ok = dispatch_mcp_tool("fire_verify", {"bundle_path": clean_res["bundle_path"]})
    assert ver_ok["ok"] is True
    assert ver_ok["integrity_status"] == "INTACT"
    assert ver_ok["claim_text"] == clean_res["claim_text"]

    tampered_path = tmp_path / "tampered.firebundle"
    raw = bytearray(Path(clean_res["bundle_path"]).read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    tampered_path.write_bytes(bytes(raw))
    ver_bad = dispatch_mcp_tool("fire_verify", {"bundle_path": str(tampered_path)})
    assert ver_bad["ok"] is False
    assert ver_bad["integrity_status"] == "TAMPERED"
    assert ver_bad["failure_state"] == "INTEGRITY_FAILURE"

    # 3. fire_replay offline without mutating bundle
    receipt_path = tmp_path / "replay_receipt.json"
    rep = dispatch_mcp_tool(
        "fire_replay",
        {
            "bundle_path": clean_res["bundle_path"],
            "mode": "cached-inputs",
            "offline": True,
            "receipt_out": str(receipt_path),
        },
    )
    assert rep["ok"] is True
    assert rep["receipt"]["bundle_unmutated"] is True
    assert rep["receipt"]["matched"] is True
    assert rep["claim_text"] == clean_res["claim_text"]
    assert receipt_path.is_file()

    # 4. fire_compare: clean vs faulty share the same EvaluationContract -> comparable (exposing right INVALID_EVALUATION)
    cmp_pair = dispatch_mcp_tool(
        "fire_compare",
        {"left_bundle_path": clean_res["bundle_path"], "right_bundle_path": faulty_res["bundle_path"]},
    )
    assert cmp_pair["ok"] is True
    assert cmp_pair["comparable"] is True
    assert cmp_pair["right_claim_state"] == ClaimState.INVALID_EVALUATION.value

    # Mismatched contract (different comparator_id & cutoff) -> refused cleanly with field-level diffs
    orig_contract = EvaluationContract.model_validate(clean_meta["contract"])
    diff_contract = orig_contract.model_copy(
        update={
            "contract_id": "e5.mismatched.contract",
            "decision": orig_contract.decision.model_copy(
                update={"comparator_id": "swapped_baseline_v2", "candidate_id": "alt_cand"}
            ),
            "time_and_geography": orig_contract.time_and_geography.model_copy(update={"cutoff": "day_plus_3"}),
            "validity": orig_contract.validity.model_copy(
                update={"required_evidence_level": EvidenceLevel.L1_INTEGRITY}
            ),
            "candidate_features": {"pipeline_variant": "alt_cand"},
        }
    )
    diff_claim = build_claim_record(
        claim_id="e5.mismatched.claim",
        run_id="run-mismatched",
        study_id=diff_contract.study_id,
        contract_digest=diff_contract.sha256(),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        study_status=diff_contract.validity.study_status,
        availability_mode=diff_contract.time_and_geography.availability_mode,
        candidate_name="alt_cand",
        baseline_name="swapped_baseline_v2",
        metric_name="auto_clear_for",
        metric_units="proportion",
        metric_direction=diff_contract.inference.direction,
        alpha=diff_contract.inference.alpha,
        required_checks={
            "g1_inputs_rights_and_schema": CheckStatus.PASS,
            "g4_leakage_label_canary": CheckStatus.PASS,
        },
        oriented_effect=0.0,
        ci_low=-0.01,
        ci_high=0.01,
        n_independent_units=5,
        extra_limitations=("Different comparator and cutoff contract.",),
        **decision_kwargs_from_contract(diff_contract),
    )
    diff_claims_doc = build_claims_document(
        run_id="run-mismatched",
        study_id=diff_contract.study_id,
        contract_digest=diff_contract.sha256(),
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        claims=(diff_claim,),
        extra_limitations=("Different comparator and cutoff contract.",),
    )
    mismatched_bundle = create_firebundle(
        tmp_path / "mismatched.firebundle",
        run_id="run-mismatched",
        comparison_id="mismatched",
        adapter_id="archived_predictions_l2",
        adapter_stages=("score",),
        omitted_stages=("fit", "calibrate"),
        contract=diff_contract,
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        folds={"outer": ["inc_test"]},
        metrics={"summary": {"ok": True}},
        checks=[
            CheckResult(
                check_id="g1_inputs_rights_and_schema",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.PASS,
                reason="Clean.",
            ),
            CheckResult(
                check_id="g4_leakage_label_canary",
                family=CheckFamily.G4_LEAKAGE,
                status=CheckStatus.PASS,
                reason="Clean.",
            ),
        ],
        claims_doc=diff_claims_doc,
    )
    cmp_bad = dispatch_mcp_tool(
        "fire_compare",
        {"left_bundle_path": clean_res["bundle_path"], "right_bundle_path": str(mismatched_bundle)},
    )
    assert cmp_bad["ok"] is False
    assert cmp_bad["comparable"] is False
    assert cmp_bad["failure_state"] == "CONTRACT_MISMATCH"
    assert "decision.comparator_id" in cmp_bad["differences"]
    assert "time_and_geography.cutoff" in cmp_bad["differences"]

    # Also verify the shipped demos/triage_mini.firebundle via MCP if present
    shipped_demo = REPO_ROOT / "demos" / "triage_mini.firebundle"
    if shipped_demo.is_file():
        demo_ver = dispatch_mcp_tool("fire_verify", {"bundle_path": str(shipped_demo)})
        assert demo_ver["ok"] is True
        assert demo_ver["integrity_status"] == "INTACT"
        demo_rep = dispatch_mcp_tool("fire_replay", {"bundle_path": str(shipped_demo), "offline": True})
        assert demo_rep["ok"] is True
        assert demo_rep["receipt"]["bundle_unmutated"] is True

    # 5. netguard SSRF / IMDS / /vsi* blocking via MCP
    ssrf_res = dispatch_mcp_tool(
        "fire_discover",
        {
            "bbox_wgs84": PARADISE_BBOX,
            "as_of_time": "2024-08-01T12:00:00Z",
            "remote_url": "http://169.254.169.254/latest/meta-data/",
        },
    )
    assert ssrf_res["ok"] is False
    assert ssrf_res["failure_state"] == "SECURITY_POLICY_BLOCKED"

    vsi_res = dispatch_mcp_tool(
        "fire_verify",
        {"bundle_path": "/vsicurl/https://earth-search.aws.element84.com/demo.firebundle"},
    )
    assert vsi_res["ok"] is False
    assert vsi_res["failure_state"] == "SECURITY_POLICY_BLOCKED"


def test_mcp_three_new_tools_and_dispatch_event_error_classification(tmp_path: Path) -> None:
    """Verify fire_inventory, fire_challenge, fire_summarize_suite, and DispatchEvent error classes."""
    recorder = DispatchRecorder()

    # 1. fire_inventory on a fresh local archive root
    archive_root = tmp_path / "mini_archive"
    archive_root.mkdir(parents=True)
    inv_out = tmp_path / "inventory.json"
    inv_res = dispatch_mcp_tool(
        "fire_inventory",
        {"root_dir": str(archive_root), "suite": "california", "out_path": str(inv_out)},
        recorder=recorder,
    )
    assert inv_res["ok"] is True
    assert inv_res["tool"] == "fire_inventory"
    assert inv_res["evidence_level"] == EvidenceLevel.L1_INTEGRITY.value
    assert inv_out.is_file()
    assert len(recorder.events) == 1
    assert isinstance(recorder.events[0], DispatchEvent)
    assert recorder.events[0].tool_name == "fire_inventory"
    assert recorder.events[0].result_status == "ok"
    assert recorder.events[0].exit_code == 0
    assert recorder.events[0].error_class == ExecutionErrorClass.NONE

    # 2. fire_challenge offline paired controls
    chal_res = dispatch_mcp_tool(
        "fire_challenge",
        {"suite": "california", "offline": True, "out_dir": str(tmp_path / "challenges")},
        recorder=recorder,
    )
    assert chal_res["ok"] is True
    assert chal_res["all_passed"] is True
    assert len(chal_res["challenges"]) >= 3
    assert recorder.events[-1].tool_name == "fire_challenge"
    assert recorder.events[-1].result_status == "ok"

    # 3. fire_summarize_suite joining inventory + runs_dir (clean empty runs_dir -> 0 corrupt bundles)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    sum_res = dispatch_mcp_tool(
        "fire_summarize_suite",
        {
            "runs_dir": str(runs_dir),
            "inventory_path": str(inv_out),
            "out_dir": str(tmp_path / "suite_report"),
        },
        recorder=recorder,
    )
    assert sum_res["ok"] is True
    assert sum_res["tool"] == "fire_summarize_suite"
    assert sum_res["corrupt_or_inconsistent_count"] == 0
    assert recorder.events[-1].tool_name == "fire_summarize_suite"
    assert recorder.events[-1].result_status == "ok"

    # 4. Separate error classification: MISSING_FILE, UNSUPPORTED_TOOL, POLICY_BLOCKED
    _, missing_ev = dispatch_mcp_tool_with_event(
        "fire_verify", {"bundle_path": str(tmp_path / "does_not_exist.firebundle")}
    )
    assert missing_ev.result_status == "error"
    assert missing_ev.error_class == ExecutionErrorClass.MISSING_FILE

    _, unsup_ev = dispatch_mcp_tool_with_event("fire_nonexistent_tool", {"x": 1})
    assert unsup_ev.result_status == "error"
    assert unsup_ev.error_class == ExecutionErrorClass.UNSUPPORTED_TOOL

    _, policy_ev = dispatch_mcp_tool_with_event(
        "fire_inventory",
        {"root_dir": "/vsicurl/https://example.com/archive"},
    )
    assert policy_ev.result_status == "blocked"
    assert policy_ev.error_class == ExecutionErrorClass.POLICY_BLOCKED

    _, cloud_ev = dispatch_mcp_tool_with_event(
        "fire_challenge",
        {"suite": "california", "offline": True, "allow_cloud_dispatch": True},
    )
    assert cloud_ev.result_status == "blocked"
    assert cloud_ev.error_class == ExecutionErrorClass.POLICY_BLOCKED


# ---------------------------------------------------------------------------
# 4. Lahaina, Maui Prospective Forecast Banner Propagation Across GP/OGC/MCP
# ---------------------------------------------------------------------------


def test_maui_prospective_experimental_banner_propagates_across_gp_ogc_and_mcp(tmp_path: Path) -> None:
    maui_args = {
        "bbox_wgs84": MAUI_BBOX,
        "as_of_time": "2026-08-08T22:00:00Z",
        "task": "fire_spread_physics",
    }

    # MCP
    mcp_maui = dispatch_mcp_tool("fire_discover", maui_args)
    assert mcp_maui["claim_state"] == ClaimState.FORECAST_NO_TRUTH.value
    assert mcp_maui["banner"] == EXPERIMENTAL_FORECAST_BANNER
    assert EXPERIMENTAL_FORECAST_BANNER in mcp_maui["claim_text"]
    assert mcp_maui["map_summary"]["properties"]["banner"] == EXPERIMENTAL_FORECAST_BANNER
    assert mcp_maui["map_summary"]["properties"]["in_california_evidence_totals"] is False

    # OGC Processes
    ogc_maui = execute_process(
        "honua-fire-discover",
        maui_args,
        execution_mode="sync",
        workdir=tmp_path / "ogc_maui",
    )
    assert ogc_maui["status"] == "successful"
    ogc_res = ogc_maui["outputs"]["result"]["value"]
    ogc_geo = ogc_maui["outputs"]["map_summary"]["value"]
    assert ogc_res["claim_state"] == ClaimState.FORECAST_NO_TRUTH.value
    assert ogc_res["banner"] == EXPERIMENTAL_FORECAST_BANNER
    assert ogc_geo["properties"]["banner"] == EXPERIMENTAL_FORECAST_BANNER

    # Honua GP
    ctx = create_local_context(
        params={"action": "discover", **maui_args},
        workdir=tmp_path / "gp_maui",
    )
    gp_res = execute(ctx)
    assert gp_res.ok is True
    assert gp_res.message and EXPERIMENTAL_FORECAST_BANNER in gp_res.message
    gp_geo = json.loads((ctx.workdir / "map_summary.geojson").read_text(encoding="utf-8"))
    assert gp_geo["properties"]["banner"] == EXPERIMENTAL_FORECAST_BANNER
    assert gp_geo["properties"]["scenario_mode"] == "prospective_forecast"


# ---------------------------------------------------------------------------
# 5. NVIDIA NeMo Agent Toolkit (NAT) + Nemotron Recipe Validation
# ---------------------------------------------------------------------------


def test_nat_fire_analyst_yaml_valid_no_finetuning_and_no_workstation_paths() -> None:
    yaml_path = REPO_ROOT / "examples" / "nat_fire_analyst" / "fire_analyst_nat.yaml"
    readme_path = REPO_ROOT / "examples" / "nat_fire_analyst" / "README.md"
    assert yaml_path.is_file()
    assert readme_path.is_file()

    raw_yaml = yaml_path.read_text(encoding="utf-8")
    raw_readme = readme_path.read_text(encoding="utf-8")
    for text in (raw_yaml, raw_readme):
        assert "/home/" not in text
        assert "C:\\" not in text

    cfg = yaml.safe_load(raw_yaml)
    assert cfg["metadata"]["license"] == "Apache-2.0"
    assert cfg["metadata"]["fine_tuning"] is False
    assert cfg["metadata"]["cloud_dispatch"]["allow_cloud_dispatch"] is False
    assert cfg["metadata"]["cloud_dispatch"]["require_explicit_max_cost_usd"] is True

    assert cfg["llms"]["nemotron_analyst"]["fine_tuning"] is False
    assert "nemotron" in cfg["llms"]["nemotron_analyst"]["model_name"].lower()

    wired_tools = set(cfg["workflow"]["tool_names"])
    assert wired_tools == {"fire_discover", "fire_run", "fire_verify", "fire_replay", "fire_compare"}
    assert set(cfg["functions"].keys()) == wired_tools

    # Referenced skills exist in repo
    for skill in cfg["skills"]:
        assert (REPO_ROOT / skill["path"]).is_file()

    assert cfg["workflow"]["guardrails"]["quote_claims_json_verbatim"] is True
    assert cfg["workflow"]["guardrails"]["required_prospective_banner"] == EXPERIMENTAL_FORECAST_BANNER


def test_mcp_fire_challenge_physics_reads_nested_results_without_true_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """fire_challenge reads actual nested physics suite status and never defaults clean_golden_passed=True."""
    from honua_fire.checks import physics_golden as phys
    from honua_fire.interfaces.mcp_server import _summarize_physics_challenge_suite

    # Missing nested fields MUST resolve to None / passed=False (never True!).
    empty_summary = _summarize_physics_challenge_suite(object())
    assert empty_summary["passed"] is False
    assert empty_summary["clean_golden_passed"] is None
    assert empty_summary["clean_rotation_passed"] is None
    assert empty_summary["unit_fault_caught"] is None
    assert empty_summary["stencil_fault_caught"] is None
    assert empty_summary["clean_golden_status"] == "UNKNOWN"

    # Forcing the wind-unit fault on clean physics MUST produce ok=False, clean_golden_passed=False.
    orig_behave = phys.check_behave_golden_values

    def _force_unit_fault(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("fault") == "none":
            kwargs["fault"] = "wind_speed_unit_mph"
        return orig_behave(*args, **kwargs)

    monkeypatch.setattr(phys, "check_behave_golden_values", _force_unit_fault)
    payload, ev = dispatch_mcp_tool_with_event(
        "fire_challenge",
        {"suite": "california", "offline": True, "out_dir": str(tmp_path / "chal"), "challenge_kind": "physics_golden"},
    )
    assert payload["ok"] is False
    assert payload["claim_state"] == ClaimState.INVALID_EVALUATION.value
    assert ev.result_status == "blocked"
    assert ev.exit_code == 2
    phys_entry = payload["challenges"][0]
    assert phys_entry["passed"] is False
    assert phys_entry["clean_golden_passed"] is False
    assert phys_entry["clean_golden_status"] == "FAIL"


def test_create_mcp_server_supports_mcp_v2_and_v1_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_mcp_server resolves MCP SDK v2 MCPServer and falls back cleanly to v1 FastMCP."""
    import sys
    import types

    from honua_fire.interfaces.mcp_server import create_mcp_server

    class _FakeServer:
        def __init__(self, name: str) -> None:
            self.name = name
            self.registered: list[str] = []

        def tool(self) -> Any:
            def _decorator(fn: Any) -> Any:
                self.registered.append(fn.__name__)
                return fn

            return _decorator

    expected_tools = [
        "fire_discover",
        "fire_run",
        "fire_verify",
        "fire_replay",
        "fire_compare",
        "fire_inventory",
        "fire_challenge",
        "fire_summarize_suite",
    ]

    # 1. MCP SDK v2 (mcp.server.mcpserver.MCPServer)
    mcp_pkg = types.ModuleType("mcp")
    srv_pkg = types.ModuleType("mcp.server")
    v2_mod = types.ModuleType("mcp.server.mcpserver")
    v2_mod.MCPServer = _FakeServer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server", srv_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", v2_mod)
    srv_v2 = create_mcp_server(server_name="test-v2")
    assert srv_v2.name == "test-v2"
    assert srv_v2.registered == expected_tools

    # 2. MCP SDK v1 fallback (mcp.server.fastmcp.FastMCP)
    monkeypatch.delitem(sys.modules, "mcp.server.mcpserver", raising=False)
    v1_mod = types.ModuleType("mcp.server.fastmcp")
    v1_mod.FastMCP = _FakeServer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", v1_mod)
    srv_v1 = create_mcp_server(server_name="test-v1")
    assert srv_v1.name == "test-v1"
    assert srv_v1.registered == expected_tools


def test_mcp_fire_replay_verify_compare_propagate_mme_threshold_divergence(tmp_path: Path) -> None:
    """Finding 1: MME threshold regression (0.0 vs 0.01) fails fire_verify, fire_replay, and fire_compare uniformly."""
    from unittest.mock import patch

    from honua_fire.evals import sandbox as sb
    from honua_fire.interfaces.mcp_server import fire_compare, fire_replay, fire_verify

    orig_build = sb.build_claim_record

    def _regressed_build(**kwargs: Any) -> Any:
        kwargs["decision_threshold"] = 0.0
        return orig_build(**kwargs)

    with patch.object(sb, "build_claim_record", _regressed_build), sb.open_fresh_sandbox(
        "p11a_l2_replay_honest_gaps_clean"
    ) as ctx:
        bundle_path = ctx.artifacts["bundle"]
        ver = fire_verify(bundle_path=bundle_path)
        assert ver["ok"] is False
        assert ver["status"] == "diverged"
        assert ver["claim_state"] == ClaimState.INVALID_EVALUATION.value
        assert ver["evidence_level"] == EvidenceLevel.L1_INTEGRITY.value
        assert ver["claim_text"].startswith("INVALID_EVALUATION")

        rep = fire_replay(
            bundle_path=bundle_path,
            mode="archived-predictions",
            offline=True,
            receipt_out=tmp_path / "regressed_receipt.json",
        )
        assert rep["ok"] is False
        assert rep["status"] == "diverged"
        assert rep["claim_state"] == ClaimState.INVALID_EVALUATION.value
        assert rep["evidence_level"] == EvidenceLevel.L1_INTEGRITY.value
        assert rep["receipt"]["matched"] is False
        assert rep["claim_text"].startswith("INVALID_EVALUATION")

        with pytest.raises(ValueError, match="failed verification"):
            fire_compare(left_bundle_path=bundle_path, right_bundle_path=bundle_path)
