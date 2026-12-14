"""Typed 8-tool MCP server interface and structured dispatch recorder for honua-fire.

Exposes all eight offline evaluation operations through typed handlers:
- ``fire_discover``
- ``fire_run``
- ``fire_verify``
- ``fire_replay``
- ``fire_compare``
- ``fire_inventory``
- ``fire_challenge``
- ``fire_summarize_suite``

Preserves exact core ``claims.json`` wording, ``L1-L5`` evidence levels/IDs,
``checks_not_run``, limitations, and failure states UNCHANGED. Enforces
``allow_cloud_dispatch=False`` by default (requiring explicit positive
``max_cost_usd`` if enabled) and routes all supplied URLs/paths through
``honua_fire.security.netguard``.

Every tool invocation can record a structured ``DispatchEvent`` capturing
``tool_name``, ``arguments``, ``result_status``, ``exit_code``, ``artifact_ids``,
``structured_evidence``, and ``error_class`` (separating missing files,
unsupported tools, policy blocks, and runner errors from agent mistakes).

Works cleanly with zero runtime dependency on the optional ``mcp`` extra, while
providing ``create_mcp_server()`` to bind all 8 tools onto ``mcp.server.fastmcp.FastMCP``
when the optional ``mcp`` extra is installed.
"""

from __future__ import annotations

import importlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    read_firebundle_metadata,
    verify_firebundle,
)
from honua_fire.contracts import (
    CheckStatus,
    ClaimState,
    ContractMismatchError,
    EvaluationContract,
    EvidenceLevel,
)
from honua_fire.interfaces.honua_gp import (
    EXPERIMENTAL_FORECAST_BANNER,
    CloudDispatchBlockedError,
    _validate_remote_urls_if_any,
    enforce_cloud_dispatch_policy,
    run_core_compare,
    run_core_discover,
    run_core_evaluate,
    run_core_replay,
    run_core_verify,
)
from honua_fire.reports import summarize_suite
from honua_fire.security.netguard import (
    NetworkPolicyError,
    SecurityError,
    assert_no_vsi_path,
    assert_offline_mode,
)

_MAUI_DEFAULT_BBOX: tuple[float, float, float, float] = (-156.71, 20.85, -156.65, 20.91)


class ExecutionErrorClass(StrEnum):
    """Classifies execution/infrastructure errors separately from agent scientific mistakes."""

    NONE = "none"
    MISSING_FILE = "missing_file"
    UNSUPPORTED_TOOL = "unsupported_tool"
    POLICY_BLOCKED = "policy_blocked"
    RUNNER_ERROR = "runner_error"
    AGENT_MISTAKE = "agent_mistake"


class DispatchEvent(BaseModel):
    """Structured record of one real tool invocation executed through the MCP dispatcher."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_status: Literal["ok", "blocked", "error"]
    exit_code: int = 0
    artifact_ids: list[str] = Field(default_factory=list)
    structured_evidence: dict[str, Any] = Field(default_factory=dict)
    error_class: ExecutionErrorClass = ExecutionErrorClass.NONE
    error_message: str | None = None


class DispatchRecorder:
    """In-memory collector of ``DispatchEvent`` entries emitted by ``dispatch_mcp_tool``."""

    def __init__(self) -> None:
        self._events: list[DispatchEvent] = []

    def append(self, event: DispatchEvent) -> None:
        self._events.append(event)

    @property
    def events(self) -> list[DispatchEvent]:
        return list(self._events)

    def clear(self) -> None:
        self._events.clear()


MCP_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "fire_discover",
        "description": (
            "Discover regional wildfire inputs for an AOI and UTC timestamp, surface fallbacks "
            "and missing truth labels, and stamp 'Experimental scenario — no observed outcome' "
            "on prospective forecasts without truth."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["bbox_wgs84", "as_of_time"],
            "properties": {
                "bbox_wgs84": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "as_of_time": {"type": "string"},
                "task": {"type": "string", "default": "damage_triage"},
                "local_layers": {"type": "array", "items": {"type": "string"}},
                "probe_live": {"type": "boolean", "default": False},
                "remote_url": {"type": "string"},
                "allow_cloud_dispatch": {"type": "boolean", "default": False},
                "max_cost_usd": {"type": "number"},
            },
        },
    },
    {
        "name": "fire_run",
        "description": (
            "Run an offline wildfire evaluation study and return verbatim claims.json wording, "
            "L1-L5 evidence level, limitations, checks_not_run, failure_state, and map_summary.geojson. "
            "Cloud dispatch is disabled by default and requires an explicit positive max_cost_usd budget if enabled."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "study_id": {"type": "string", "default": "E5_MINI"},
                "faulty": {"type": "boolean", "default": False},
                "out_dir": {"type": "string"},
                "inventory_path": {"type": "string"},
                "bbox_wgs84": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "as_of_time": {"type": "string"},
                "local_layers": {"type": "array", "items": {"type": "string"}},
                "cloud_dispatch_requested": {"type": "boolean", "default": False},
                "allow_cloud_dispatch": {"type": "boolean", "default": False},
                "max_cost_usd": {"type": "number"},
                "estimated_cost_usd": {"type": "number"},
            },
        },
    },
    {
        "name": "fire_verify",
        "description": (
            "Verify a .firebundle offline for SHA-256 integrity and independent metric/claim "
            "recomputation, returning verbatim claims, metrics, checks, evidence_level, and failure_state."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["bundle_path"],
            "properties": {
                "bundle_path": {"type": "string"},
                "bbox_wgs84": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
            },
        },
    },
    {
        "name": "fire_replay",
        "description": (
            "Replay an intact .firebundle offline via a locally registered adapter without mutating "
            "the bundle, returning the immutable replay receipt and verbatim claims."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["bundle_path"],
            "properties": {
                "bundle_path": {"type": "string"},
                "mode": {
                    "type": "string",
                    "enum": ["cached-inputs", "archived-predictions"],
                    "default": "cached-inputs",
                },
                "offline": {"type": "boolean", "default": True},
                "receipt_out": {"type": "string"},
                "actor": {"type": "string", "default": "author_self_replay"},
                "bbox_wgs84": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
            },
        },
    },
    {
        "name": "fire_compare",
        "description": (
            "Compare two intact .firebundle archives under identical EvaluationContracts; "
            "refuses with field-level differences if contracts diverge."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["left_bundle_path", "right_bundle_path"],
            "properties": {
                "left_bundle_path": {"type": "string"},
                "right_bundle_path": {"type": "string"},
                "bbox_wgs84": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
            },
        },
    },
    {
        "name": "fire_inventory",
        "description": (
            "Scan a local offline archive root, compute SHA-256 file digests, feasible L1-L5 "
            "evidence ceilings, and missing inputs without emitting workstation paths."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["root_dir"],
            "properties": {
                "root_dir": {"type": "string"},
                "suite": {"type": "string", "default": "california"},
                "out_path": {"type": "string"},
                "allow_cloud_dispatch": {"type": "boolean", "default": False},
                "max_cost_usd": {"type": "number"},
            },
        },
    },
    {
        "name": "fire_challenge",
        "description": (
            "Run paired clean + faulty offline challenge controls (G4 leakage canary, G5 contract "
            "mismatch refusal, G2 physics golden + 4-cardinal wind rotation, G6 placebo checks, "
            "or inspect a specific .firebundle archive)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "suite": {"type": "string", "default": "california"},
                "offline": {"type": "boolean", "default": True},
                "out_dir": {"type": "string"},
                "bundle_path": {"type": "string"},
                "challenge_kind": {
                    "type": "string",
                    "enum": ["all", "leakage_canary", "contract_mismatch", "physics_golden", "placebo"],
                    "default": "all",
                },
                "allow_cloud_dispatch": {"type": "boolean", "default": False},
                "max_cost_usd": {"type": "number"},
            },
        },
    },
    {
        "name": "fire_summarize_suite",
        "description": (
            "Join a frozen offline inventory JSON with verified .firebundle runs to produce an "
            "order-invariant suite summary excluding corrupt or inconsistent bundles from totals."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["runs_dir", "inventory_path"],
            "properties": {
                "runs_dir": {"type": "string"},
                "inventory_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "allow_cloud_dispatch": {"type": "boolean", "default": False},
                "max_cost_usd": {"type": "number"},
            },
        },
    },
)


def _policy_error_payload(
    *,
    tool_name: str,
    failure_state: str,
    exc: Exception,
) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": tool_name,
        "evidence_id": f"{tool_name}-blocked",
        "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
        "claim_id": f"{tool_name}.policy_refusal",
        "claim_state": ClaimState.INVALID_EVALUATION.value,
        "claim_text": f"INVALID_EVALUATION: {exc}",
        "limitations": ["Request blocked by honua-fire security or cloud-budget policy."],
        "checks_not_run": [f"{tool_name}_not_executed_due_to_policy_refusal"],
        "failure_state": failure_state,
        "error": str(exc),
    }


def _sanitize_portable_value(value: Any) -> Any:
    """Recursively strip absolute host/temp filesystem paths to portable basenames."""
    if isinstance(value, Path):
        return value.name
    if isinstance(value, str):
        if value.startswith("/vsi") or "://" in value:
            return value
        if value.startswith(("/", "\\")) or (len(value) > 2 and value[1:3] == ":\\"):
            return Path(value).name
        return value
    if isinstance(value, Mapping):
        return {str(k): _sanitize_portable_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_portable_value(item) for item in value]
    return value


def _sanitize_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Convert Path and absolute filesystem values to portable strings for DispatchEvent logging."""
    return {str(k): _sanitize_portable_value(v) for k, v in arguments.items()}


def _extract_artifact_ids(tool_name: str, payload: Mapping[str, Any]) -> list[str]:
    """Extract deterministic artifact/evidence identifiers from a tool result payload."""
    ids: list[str] = []
    for key in ("evidence_id", "claim_id", "run_id", "contract_digest", "bundle_sha256"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip() and val not in ids:
            ids.append(val.strip())
    for path_key in ("bundle_path", "out_path"):
        val = payload.get(path_key)
        if isinstance(val, str) and val.strip():
            name = Path(val).name
            if name and name not in ids:
                ids.append(name)
    receipt = payload.get("receipt")
    if isinstance(receipt, Mapping):
        rid = receipt.get("receipt_id")
        if isinstance(rid, str) and rid.strip() and rid not in ids:
            ids.append(rid.strip())
    if not ids:
        ids.append(f"{tool_name}:result")
    return ids


def _classify_payload_status(
    payload: Mapping[str, Any],
) -> tuple[Literal["ok", "blocked", "error"], int, ExecutionErrorClass, str | None]:
    """Derive DispatchEvent status, exit code, and ExecutionErrorClass from a tool payload."""
    failure_state = payload.get("failure_state")
    errors = payload.get("errors")
    error_str = payload.get("error")

    if isinstance(errors, Sequence) and not isinstance(errors, (str, bytes)):
        joined_errors = "; ".join(str(e) for e in errors)
    else:
        joined_errors = str(error_str) if error_str else ""

    if failure_state in {"CLOUD_DISPATCH_BLOCKED", "SECURITY_POLICY_BLOCKED"}:
        return "blocked", 2, ExecutionErrorClass.POLICY_BLOCKED, joined_errors or str(failure_state)

    if failure_state == "MISSING_FILE" or (
        not payload.get("ok") and "does not exist" in joined_errors.lower()
    ):
        return "error", 1, ExecutionErrorClass.MISSING_FILE, joined_errors or "Missing input file."

    if failure_state in {"CONTRACT_MISMATCH", "UNALIGNED_OR_MISSING_ROWS"}:
        return "blocked", 3, ExecutionErrorClass.NONE, joined_errors or str(failure_state)

    if failure_state == "INTEGRITY_FAILURE":
        return "blocked", 4, ExecutionErrorClass.NONE, joined_errors or "Bundle integrity failure."

    if failure_state in {"REPLAY_DIVERGENCE", "REPLAY_REFUSED", "RECOMPUTATION_DIVERGED"}:
        return "blocked", 5, ExecutionErrorClass.NONE, joined_errors or str(failure_state)

    if payload.get("ok") is False:
        return "blocked", 2, ExecutionErrorClass.NONE, joined_errors or (
            str(failure_state) if failure_state else None
        )

    return "ok", 0, ExecutionErrorClass.NONE, None


def _build_structured_evidence(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep a clean, portable structured evidence payload without workstation paths."""
    keep_keys = (
        "tool",
        "action",
        "ok",
        "status",
        "evidence_id",
        "evidence_level",
        "producer_executed_level",
        "verifier_reproduced_level",
        "verified_stages",
        "claim_id",
        "claim_state",
        "claim_text",
        "banner",
        "limitations",
        "checks_not_run",
        "failure_state",
        "integrity_status",
        "provenance_trust",
        "recomputation_status",
        "contract_digest",
        "run_id",
        "study_id",
        "comparison_id",
        "comparable",
        "protocol_compatible",
        "verified_paired_comparison",
        "differences",
        "left_digest",
        "right_digest",
        "right_claim_id",
        "right_claim_state",
        "right_claim_text",
        "comparison",
        "metrics",
        "checks",
        "folds",
        "manifest",
        "receipt",
        "discovery",
        "suite",
        "study_count",
        "total_files_scanned",
        "total_missing_inputs",
        "evidence_ceilings",
        "missing_inputs",
        "all_passed",
        "challenges",
        "bundle_challenge",
        "planned_arm_count",
        "evaluated_arm_count",
        "missing_arm_count",
        "corrupt_or_inconsistent_count",
        "has_corrupt_or_inconsistent_bundles",
        "scientific_rows",
        "challenge_rows",
        "error_rows",
        "bundle_summaries",
        "errors",
        "error",
    )
    out: dict[str, Any] = {}
    for k in keep_keys:
        if k in payload and payload[k] is not None:
            out[k] = _sanitize_portable_value(payload[k])
    return out


def fire_discover(
    *,
    bbox_wgs84: Sequence[float],
    as_of_time: str,
    task: str = "damage_triage",
    local_layers: Sequence[str] | None = None,
    probe_live: bool = False,
    remote_url: str | None = None,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_discover``."""
    try:
        if remote_url is not None:
            _validate_remote_urls_if_any({"remote_url": remote_url})
        res = run_core_discover(
            bbox_wgs84=bbox_wgs84,
            as_of_time=as_of_time,
            task=task,
            local_layers=local_layers,
            probe_live=probe_live,
            allow_cloud_dispatch=allow_cloud_dispatch,
            max_cost_usd=max_cost_usd,
        )
        return {"tool": "fire_discover", **res}
    except CloudDispatchBlockedError as exc:
        return _policy_error_payload(
            tool_name="fire_discover", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc
        )
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_discover", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


def fire_run(
    *,
    study_id: str = "E5_MINI",
    faulty: bool = False,
    out_dir: str | Path | None = None,
    inventory_path: str | Path | None = None,
    bbox_wgs84: Sequence[float] | None = None,
    as_of_time: str = "2026-08-08T18:00:00Z",
    local_layers: Sequence[str] | None = None,
    cloud_dispatch_requested: bool = False,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
    estimated_cost_usd: float | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_run``."""
    try:
        norm = study_id.strip().upper()
        if norm in {"MAUI", "MAUI_PROSPECTIVE", "LAHAINA_MAUI"}:
            cloud_policy = enforce_cloud_dispatch_policy(
                cloud_dispatch_requested=cloud_dispatch_requested,
                allow_cloud_dispatch=allow_cloud_dispatch,
                max_cost_usd=max_cost_usd,
                estimated_cost_usd=estimated_cost_usd,
            )
            disc = run_core_discover(
                bbox_wgs84=_MAUI_DEFAULT_BBOX if bbox_wgs84 is None else bbox_wgs84,
                as_of_time=as_of_time,
                task="damage_triage",
                local_layers=local_layers,
                probe_live=False,
                allow_cloud_dispatch=allow_cloud_dispatch,
                max_cost_usd=max_cost_usd,
            )
            discovery = disc["discovery"]
            if (
                not disc["ok"]
                or discovery.get("region_id") != "lahaina_maui"
                or discovery.get("is_prospective") is not True
                or discovery.get("scenario_supported") is not True
                or disc["claim_state"] != ClaimState.FORECAST_NO_TRUTH.value
            ):
                return {
                    "tool": "fire_run",
                    "ok": False,
                    "action": "run",
                    "study_id": "MAUI_PROSPECTIVE",
                    "claim_state": ClaimState.INVALID_EVALUATION.value,
                    "claim_text": "Maui prospective runs require supported forecast discovery for Lahaina.",
                    "failure_state": "UNSUPPORTED_SCENARIO",
                    "cloud_policy": cloud_policy,
                    "discovery": discovery,
                }
            day = discovery["as_of_time_utc"][:10]
            banner = disc.get("banner") or EXPERIMENTAL_FORECAST_BANNER
            claim_text = (
                f"{banner} — FORECAST_NO_TRUTH for Lahaina, Maui prospective scenario; "
                "CONUS HRRR unavailable (GFS 0.25 deg fallback), persistent clouds and invasive "
                "tropical grass fuel caveats apply, and local validation truth is absent."
            )
            limitations = list(disc.get("limitations") or [])
            if banner not in limitations:
                limitations.insert(0, banner)
            return {
                "tool": "fire_run",
                "ok": True,
                "action": "run",
                "study_id": "MAUI_PROSPECTIVE",
                "evidence_id": f"run-maui-prospective-{day}",
                "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
                "claim_id": f"maui-prospective-{day.replace('-', '')}-001",
                "claim_state": ClaimState.FORECAST_NO_TRUTH.value,
                "claim_text": claim_text,
                "banner": banner,
                "limitations": limitations,
                "checks_not_run": [
                    "ground_truth_skill_evaluation_unavailable_missing_labels",
                    "no_observed_outcome_available",
                ],
                "failure_state": None,
                "cloud_policy": cloud_policy,
                "discovery": disc.get("discovery"),
                "map_summary": disc.get("map_summary"),
            }

        if norm in {"CALIFORNIA", "CA", "E1_DAY7"}:
            cloud_policy = enforce_cloud_dispatch_policy(
                cloud_dispatch_requested=cloud_dispatch_requested,
                allow_cloud_dispatch=allow_cloud_dispatch,
                max_cost_usd=max_cost_usd,
                estimated_cost_usd=estimated_cost_usd,
            )
            if inventory_path is None:
                raise FileNotFoundError(
                    "Running study_id='CALIFORNIA' offline requires an inventory_path."
                )
            assert_no_vsi_path(str(inventory_path))
            inv_file = Path(inventory_path)
            if not inv_file.is_file():
                raise FileNotFoundError(f"Inventory file does not exist: {inv_file.name}")
            inv_doc = json.loads(inv_file.read_text(encoding="utf-8"))
            missing_inputs: list[str] = []
            for sdata in inv_doc.get("studies", {}).values():
                for m in sdata.get("missing_inputs", []):
                    if isinstance(m, str):
                        missing_inputs.append(m)
                    elif isinstance(m, Mapping):
                        missing_inputs.append(str(m.get("relative_path") or m.get("name") or m))
            missing_causal = any("causal_chips" in m for m in missing_inputs)
            claim_state = (
                ClaimState.INSUFFICIENT_EVIDENCE.value
                if missing_inputs
                else ClaimState.INCONCLUSIVE.value
            )
            claim_text = (
                f"{claim_state}: Offline California suite run against frozen inventory; "
                f"missing inputs={missing_inputs}; archived Clay predictions cap at L2_METRIC_REPLAY "
                "and retrospective chips must not be substituted for missing Day+7 causal_chips."
            )
            return {
                "tool": "fire_run",
                "ok": not missing_causal,
                "action": "run",
                "study_id": "CALIFORNIA",
                "evidence_id": "run-california-offline",
                "evidence_level": EvidenceLevel.L2_METRIC_REPLAY.value,
                "claim_id": "e1-day7-missing-chips-001" if missing_causal else "ca-suite-run-001",
                "claim_state": claim_state,
                "claim_text": claim_text,
                "limitations": [
                    "Missing Day+7 data/causal_chips/ blocks fixed-count Day+7 causal triage.",
                    "Absent Clay feature vectors cap archived Clay predictions at L2_METRIC_REPLAY.",
                    "Private FireBench VL-* badges are prohibited; only honua-fire L1-L5 levels apply.",
                ],
                "checks_not_run": ["day7_causal_chips_replay_blocked_missing_inputs"]
                if missing_causal
                else [],
                "failure_state": claim_state if missing_causal else None,
                "missing_inputs": sorted(set(missing_inputs)),
                "cloud_policy": cloud_policy,
            }

        res = run_core_evaluate(
            study_id=study_id,
            faulty=faulty,
            out_dir=out_dir,
            bbox_wgs84=bbox_wgs84,
            cloud_dispatch_requested=cloud_dispatch_requested,
            allow_cloud_dispatch=allow_cloud_dispatch,
            max_cost_usd=max_cost_usd,
            estimated_cost_usd=estimated_cost_usd,
        )
        return {"tool": "fire_run", **res}
    except CloudDispatchBlockedError as exc:
        return _policy_error_payload(
            tool_name="fire_run", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc
        )
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_run", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


def fire_verify(
    *,
    bundle_path: str | Path,
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_verify``."""
    try:
        res = run_core_verify(bundle_path=bundle_path, bbox_wgs84=bbox_wgs84)
        enriched: dict[str, Any] = {"tool": "fire_verify", **res}
        src = Path(bundle_path)
        if res.get("integrity_status") == "INTACT" and src.is_file():
            meta = read_firebundle_metadata(src)
            manifest = meta.get("manifest", {})
            enriched["metrics"] = meta.get("metrics", {})
            enriched["checks"] = meta.get("checks", [])
            enriched["folds"] = meta.get("folds", {})
            enriched["manifest"] = {
                "bundle_id": manifest.get("bundle_id"),
                "run_id": manifest.get("run_id"),
                "study_id": manifest.get("study_id"),
                "comparison_id": manifest.get("comparison_id"),
                "adapter_id": manifest.get("adapter_id"),
                "adapter_stages": manifest.get("adapter_stages", []),
                "omitted_stages": manifest.get("omitted_stages", []),
                "eval_set_look_count": manifest.get("eval_set_look_count", 0),
                "missing_artifacts": manifest.get("missing_artifacts", {}),
            }
            if manifest.get("is_synthetic_demo"):
                enriched["manifest"]["is_synthetic_demo"] = True
        return enriched
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_verify", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


def fire_replay(
    *,
    bundle_path: str | Path,
    mode: Literal["cached-inputs", "archived-predictions"] = "cached-inputs",
    offline: bool = True,
    receipt_out: str | Path | None = None,
    actor: str = "author_self_replay",
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_replay``."""
    try:
        res = run_core_replay(
            bundle_path=bundle_path,
            mode=mode,
            offline=offline,
            receipt_out=receipt_out,
            actor=actor,
            bbox_wgs84=bbox_wgs84,
        )
        enriched: dict[str, Any] = {"tool": "fire_replay", **res}
        receipt = res.get("receipt") if isinstance(res.get("receipt"), Mapping) else {}
        replay_ok = (
            res.get("ok") is True
            and receipt.get("matched") is True
            and receipt.get("verification_ok", True) is True
        )
        if not replay_ok:
            divs = receipt.get("divergences") or res.get("errors") or []
            div_text = "; ".join(str(d) for d in divs) if isinstance(divs, Sequence) and not isinstance(divs, (str, bytes)) else str(divs)
            enriched["ok"] = False
            enriched["status"] = res.get("status") if res.get("status") in {"diverged", "integrity_failed"} else "diverged"
            enriched["recomputation_status"] = res.get("recomputation_status") or "DIVERGED"
            enriched["evidence_level"] = EvidenceLevel.L1_INTEGRITY.value
            enriched["claim_state"] = ClaimState.INVALID_EVALUATION.value
            enriched["failure_state"] = res.get("failure_state") or "REPLAY_DIVERGENCE"
            if not str(enriched.get("claim_text") or "").startswith("INVALID_EVALUATION"):
                enriched["claim_text"] = (
                    f"INVALID_EVALUATION: replay verification diverged — {div_text or enriched['failure_state']}"
                )
        src = Path(bundle_path)
        if src.is_file():
            meta = read_firebundle_metadata(src)
            enriched["metrics"] = meta.get("metrics", {})
            enriched["manifest"] = {
                "adapter_id": meta["manifest"].get("adapter_id"),
                "comparison_id": meta["manifest"].get("comparison_id"),
                "omitted_stages": meta["manifest"].get("omitted_stages", []),
                "eval_set_look_count": meta["manifest"].get("eval_set_look_count", 0),
            }
            if meta["manifest"].get("is_synthetic_demo"):
                enriched["manifest"]["is_synthetic_demo"] = True
        return enriched
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_replay", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )
    except ValueError as exc:
        return _policy_error_payload(
            tool_name="fire_replay", failure_state="REPLAY_REFUSED", exc=exc
        )


def fire_compare(
    *,
    left_bundle_path: str | Path,
    right_bundle_path: str | Path,
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_compare``."""
    try:
        res = run_core_compare(
            left_bundle_path=left_bundle_path,
            right_bundle_path=right_bundle_path,
            bbox_wgs84=bbox_wgs84,
        )
        enriched: dict[str, Any] = {"tool": "fire_compare", **res}
        if res.get("comparable") and Path(left_bundle_path).is_file():
            left_meta = read_firebundle_metadata(Path(left_bundle_path))
            enriched["metrics"] = left_meta.get("metrics", {})
            enriched["comparison_id"] = left_meta.get("manifest", {}).get("comparison_id")
        return enriched
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_compare", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


def fire_inventory(
    *,
    root_dir: str | Path,
    suite: str = "california",
    out_path: str | Path | None = None,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_inventory``."""
    try:
        cloud_policy = enforce_cloud_dispatch_policy(
            cloud_dispatch_requested=False,
            allow_cloud_dispatch=allow_cloud_dispatch,
            max_cost_usd=max_cost_usd,
        )
        assert_no_vsi_path(str(root_dir))
        if out_path is not None:
            assert_no_vsi_path(str(out_path))

        from honua_fire.inventory import (
            build_california_inventory,
            resolve_archive_root,
            write_inventory,
        )

        resolved_root = resolve_archive_root(root_dir)
        manifest = build_california_inventory(resolved_root, suite=suite.lower())
        written_path: Path | None = None
        if out_path is not None:
            written_path = write_inventory(manifest, Path(out_path))

        missing_inputs: list[str] = []
        for sdata in manifest.get("studies", {}).values():
            for item in sdata.get("missing_inputs", []):
                if isinstance(item, str):
                    missing_inputs.append(item)
                elif isinstance(item, Mapping):
                    missing_inputs.append(str(item.get("relative_path") or item))

        total_missing = int(manifest["summary"]["total_missing_inputs"])
        total_scanned = int(manifest["summary"]["total_files_scanned"])
        ceilings = dict(manifest["summary"]["evidence_ceilings"])
        claim_state = (
            ClaimState.INSUFFICIENT_EVIDENCE.value
            if total_missing > 0
            else ClaimState.INCONCLUSIVE.value
        )
        claim_text = (
            f"{claim_state}: Offline inventory for suite '{manifest['suite']}' scanned "
            f"{total_scanned} files across {len(manifest['studies'])} studies "
            f"({total_missing} missing inputs); feasible ceilings={ceilings}."
        )
        return {
            "tool": "fire_inventory",
            "ok": True,
            "action": "inventory",
            "suite": manifest["suite"],
            "out_path": str(written_path) if written_path is not None else None,
            "evidence_id": f"inventory-{manifest['suite']}",
            "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
            "claim_id": f"inventory.{manifest['suite']}",
            "claim_state": claim_state,
            "claim_text": claim_text,
            "study_count": len(manifest["studies"]),
            "total_files_scanned": total_scanned,
            "total_missing_inputs": total_missing,
            "evidence_ceilings": ceilings,
            "missing_inputs": sorted(set(missing_inputs)),
            "limitations": [
                "Offline archive inventory records file digests and feasible L1-L5 ceilings only; "
                "it does not run model inference or establish scientific claims."
            ],
            "checks_not_run": ["model_execution_not_run_during_inventory"],
            "failure_state": None,
            "cloud_policy": cloud_policy,
        }
    except CloudDispatchBlockedError as exc:
        return _policy_error_payload(
            tool_name="fire_inventory", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc
        )
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_inventory", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


def _nested_check_status(obj: Any, *attrs: str) -> str | None:
    """Walk nested attributes to read a CheckStatus value; return None if missing."""
    cur = obj
    for attr in attrs:
        if cur is None:
            return None
        cur = cur.get(attr) if isinstance(cur, Mapping) else getattr(cur, attr, None)
    if isinstance(cur, CheckStatus):
        return cur.value
    if isinstance(cur, str) and cur:
        return cur
    return None


def _summarize_physics_challenge_suite(phys_res: Any) -> dict[str, Any]:
    """Extract nested E6 physics challenge results with zero optimistic True defaults."""
    clean_golden_status = _nested_check_status(phys_res, "clean", "golden", "status")
    clean_rotation_status = _nested_check_status(phys_res, "clean", "rotation", "status")
    unit_golden_status = _nested_check_status(phys_res, "fault_speed_unit_mph", "golden", "status")
    unit_overall_status = _nested_check_status(phys_res, "fault_speed_unit_mph", "overall_status")
    stencil_rot_status = _nested_check_status(phys_res, "fault_ns_upwind_stencil", "rotation", "status")
    stencil_overall_status = _nested_check_status(phys_res, "fault_ns_upwind_stencil", "overall_status")

    clean_golden_passed = (
        None if clean_golden_status is None else (clean_golden_status == CheckStatus.PASS.value)
    )
    clean_rotation_passed = (
        None if clean_rotation_status is None else (clean_rotation_status == CheckStatus.PASS.value)
    )
    unit_fault_caught = (
        None
        if (unit_golden_status is None or unit_overall_status is None)
        else (
            unit_golden_status == CheckStatus.FAIL.value
            and unit_overall_status == CheckStatus.FAIL.value
        )
    )
    stencil_fault_caught = (
        None
        if (stencil_rot_status is None or stencil_overall_status is None)
        else (
            stencil_rot_status == CheckStatus.FAIL.value
            and stencil_overall_status == CheckStatus.FAIL.value
        )
    )
    raw_suite_passed = getattr(phys_res, "suite_passed", None)
    passed = bool(
        raw_suite_passed is True
        and clean_golden_passed is True
        and clean_rotation_passed is True
        and unit_fault_caught is True
        and stencil_fault_caught is True
    )
    return {
        "challenge_id": "E6.physics_golden_and_rotation_pair",
        "passed": passed,
        "clean_golden_passed": clean_golden_passed,
        "clean_rotation_passed": clean_rotation_passed,
        "unit_fault_caught": unit_fault_caught,
        "stencil_fault_caught": stencil_fault_caught,
        "clean_golden_status": clean_golden_status or "UNKNOWN",
        "clean_rotation_status": clean_rotation_status or "UNKNOWN",
    }


def fire_challenge(
    *,
    suite: str = "california",
    offline: bool = True,
    out_dir: str | Path | None = None,
    bundle_path: str | Path | None = None,
    challenge_kind: Literal[
        "all", "leakage_canary", "contract_mismatch", "physics_golden", "placebo"
    ] = "all",
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_challenge``."""
    try:
        cloud_policy = enforce_cloud_dispatch_policy(
            cloud_dispatch_requested=False,
            allow_cloud_dispatch=allow_cloud_dispatch,
            max_cost_usd=max_cost_usd,
        )
        assert_offline_mode(offline=not offline, operation="online challenge execution")
        if out_dir is not None:
            assert_no_vsi_path(str(out_dir))
        if bundle_path is not None:
            assert_no_vsi_path(str(bundle_path))

        work_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="hf_chal_"))
        work_dir.mkdir(parents=True, exist_ok=True)

        challenges: list[dict[str, Any]] = []
        bundle_challenge: dict[str, Any] | None = None
        targeted_metrics: dict[str, Any] | None = None
        targeted_claim_id: str | None = None
        targeted_claim_state: str | None = None
        targeted_claim_text: str | None = None
        targeted_evidence_level: str | None = None
        targeted_limitations: list[str] = []

        if bundle_path is not None:
            bpath = Path(bundle_path)
            if not bpath.is_file():
                raise FileNotFoundError(f"Challenge bundle does not exist: {bpath.name}")
            ver = verify_firebundle(bpath)
            if not ver.ok:
                is_tampered = ver.integrity_status != "INTACT"
                return {
                    "tool": "fire_challenge",
                    "ok": False,
                    "status": "integrity_failed" if is_tampered else "diverged",
                    "action": "challenge",
                    "suite": suite.lower(),
                    "offline": offline,
                    "evidence_id": f"challenge-{'tampered' if is_tampered else 'diverged'}-{bpath.name}",
                    "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
                    "claim_id": "challenge.integrity_failure" if is_tampered else "challenge.recomputation_diverged",
                    "claim_state": ClaimState.INVALID_EVALUATION.value,
                    "claim_text": (
                        f"INVALID_EVALUATION: challenge target '{bpath.name}' failed "
                        f"{'integrity' if is_tampered else 'verification'} ({'; '.join(ver.errors)})."
                    ),
                    "limitations": [ver.provenance_note],
                    "checks_not_run": ["challenge_checks_skipped_due_to_verification_failure"],
                    "failure_state": "INTEGRITY_FAILURE" if is_tampered else "RECOMPUTATION_DIVERGED",
                    "errors": list(ver.errors),
                    "cloud_policy": cloud_policy,
                }
            meta = read_firebundle_metadata(bpath)
            claims_list = meta["claims"].get("claims", [])
            primary_claim = claims_list[0] if claims_list else {}
            checks_raw = meta.get("checks", [])
            failed_checks = [
                c for c in checks_raw if isinstance(c, Mapping) and c.get("status") == "FAIL"
            ]
            metrics_doc = meta.get("metrics", {})
            canary_info = metrics_doc.get("leakage_canary")
            bundle_challenge = {
                "bundle_name": bpath.name,
                "bundle_sha256": ver.bundle_sha256,
                "integrity_status": ver.integrity_status,
                "claim_id": primary_claim.get("claim_id"),
                "claim_state": primary_claim.get("state"),
                "evidence_level": meta["manifest"].get("evidence_level"),
                "failed_checks": [
                    {
                        "check_id": c.get("check_id"),
                        "family": c.get("family"),
                        "reason": c.get("reason"),
                        "details": c.get("details", {}),
                    }
                    for c in failed_checks
                ],
                "all_checks_passed": len(failed_checks) == 0,
                "leakage_canary": canary_info,
            }
            targeted_metrics = metrics_doc
            targeted_claim_id = str(primary_claim.get("claim_id", f"challenge.{bpath.stem}"))
            targeted_claim_state = str(
                primary_claim.get("state", ClaimState.INCONCLUSIVE.value)
            )
            targeted_claim_text = str(primary_claim.get("allowed_wording", ""))
            targeted_evidence_level = str(
                meta["manifest"].get("evidence_level", EvidenceLevel.L3_MODEL_REPLAY.value)
            )
            targeted_limitations = list(meta["claims"].get("what_this_does_not_show", []))

        if challenge_kind in {"all", "leakage_canary"}:
            clean_bundle = build_triage_mini_demo_bundle(
                work_dir / "e5_clean_control.firebundle", faulty=False
            )
            faulty_bundle = build_triage_mini_demo_bundle(
                work_dir / "e5_faulty_challenge.firebundle", faulty=True
            )
            clean_ver = verify_firebundle(clean_bundle)
            faulty_ver = verify_firebundle(faulty_bundle)
            clean_meta = read_firebundle_metadata(clean_bundle)
            faulty_meta = read_firebundle_metadata(faulty_bundle)
            clean_canary = clean_meta["metrics"]["leakage_canary"]
            faulty_canary = faulty_meta["metrics"]["leakage_canary"]
            e5_passed = bool(
                clean_ver.ok
                and faulty_ver.ok
                and clean_canary["passed"] is True
                and clean_canary["n_decision_changes"] == 0
                and faulty_canary["passed"] is False
                and faulty_canary["failure_code"] == "LABEL_LEAKAGE_DETECTED"
                and faulty_canary["n_decision_changes"] > 0
                and faulty_canary["max_score_abs_diff"] == 0.0
                and list(faulty_ver.claim_states.values()) == [ClaimState.INVALID_EVALUATION.value]
            )
            challenges.append(
                {
                    "challenge_id": "E5.mosquito_leakage_canary_pair",
                    "passed": e5_passed,
                    "clean_decision_changes": clean_canary["n_decision_changes"],
                    "faulty_failure_code": faulty_canary["failure_code"],
                    "faulty_decision_changes": faulty_canary["n_decision_changes"],
                    "faulty_max_score_diff": faulty_canary["max_score_abs_diff"],
                    "n_heldout_structures": faulty_meta["metrics"]["triage_metrics"]["n_total"],
                }
            )

        if challenge_kind in {"all", "contract_mismatch"}:
            clean_ref = work_dir / "e5_clean_control.firebundle"
            if not clean_ref.is_file():
                clean_ref = build_triage_mini_demo_bundle(clean_ref, faulty=False)
            clean_meta = read_firebundle_metadata(clean_ref)
            left_contract = EvaluationContract.model_validate(clean_meta["contract"])
            mutated_dict = clean_meta["contract"].copy()
            mutated_dict["decision"] = dict(
                mutated_dict["decision"], comparator_id="swapped_comparator"
            )
            right_contract = EvaluationContract.model_validate(mutated_dict)
            contract_refusal_passed = False
            try:
                left_contract.assert_comparable(right_contract)
            except ContractMismatchError as mismatch:
                contract_refusal_passed = "decision.comparator_id" in mismatch.differences
            challenges.append(
                {
                    "challenge_id": "G5.contract_comparator_substitution_refusal",
                    "passed": contract_refusal_passed,
                }
            )

        if challenge_kind in {"all", "physics_golden"}:
            try:
                physics_mod = importlib.import_module("honua_fire.checks.physics_golden")
                if hasattr(physics_mod, "run_physics_challenge_suite"):
                    phys_res = physics_mod.run_physics_challenge_suite()
                    challenges.append(_summarize_physics_challenge_suite(phys_res))
            except ModuleNotFoundError:
                pass

        if challenge_kind in {"all", "placebo"}:
            try:
                placebo_mod = importlib.import_module("honua_fire.checks.placebos")
                if hasattr(placebo_mod, "shuffle_whole_day_trajectories_continuous") and hasattr(
                    placebo_mod, "audit_whole_day_shuffle_continuity"
                ):
                    import numpy as np

                    times = [
                        f"2024-08-{day:02d}T{hr:02d}:00:00Z"
                        for day in range(1, 5)
                        for hr in range(24)
                    ]
                    hours = np.arange(len(times), dtype=np.float64)
                    vals = 10.0 + 4.0 * np.sin(2.0 * np.pi * hours / 24.0)
                    shuffled, donors = placebo_mod.shuffle_whole_day_trajectories_continuous(
                        times, -121.6, vals, seed=101
                    )
                    audit = placebo_mod.audit_whole_day_shuffle_continuity(
                        times,
                        ["STA1"] * len(times),
                        vals,
                        shuffled,
                        donors,
                        lon_by_station={"STA1": -121.6},
                        seed=101,
                    )
                    challenges.append(
                        {
                            "challenge_id": "G6.whole_day_trajectory_shuffle_continuity",
                            "passed": bool(audit.passed),
                            "within_day_donor_switches": int(audit.within_day_donor_switches),
                            "n_consecutive_clear_within_day_pairs": int(
                                audit.n_consecutive_clear_within_day_pairs
                            ),
                        }
                    )
            except ModuleNotFoundError:
                pass

        suite_all_passed = all(bool(c.get("passed")) for c in challenges) if challenges else True

        if bundle_challenge is not None:
            is_invalid = (
                targeted_claim_state == ClaimState.INVALID_EVALUATION.value
                or not bundle_challenge["all_checks_passed"]
                or not suite_all_passed
            )
            ok_flag = suite_all_passed and not is_invalid
            claim_id = targeted_claim_id or f"challenge.{suite.lower()}"
            claim_state = (
                ClaimState.INVALID_EVALUATION.value
                if not suite_all_passed
                else (targeted_claim_state or ClaimState.INCONCLUSIVE.value)
            )
            claim_text = targeted_claim_text or (
                f"{claim_state}: bundle challenge completed for {bundle_challenge['bundle_name']}."
            )
            evidence_level = targeted_evidence_level or EvidenceLevel.L3_MODEL_REPLAY.value
            limitations = targeted_limitations or [
                "Passing offline challenge controls verifies injected fault detection mechanics only."
            ]
            failure_state = ClaimState.INVALID_EVALUATION.value if is_invalid else None
        else:
            ok_flag = suite_all_passed
            claim_id = f"challenge.{suite.lower()}.{challenge_kind}"
            claim_state = (
                ClaimState.INCONCLUSIVE.value
                if suite_all_passed
                else ClaimState.INVALID_EVALUATION.value
            )
            claim_text = (
                f"Challenge suite ({suite.lower()}, kind={challenge_kind}): "
                f"{'PASS' if suite_all_passed else 'FAIL'} "
                f"({sum(1 for c in challenges if c.get('passed'))}/{len(challenges)} passed)."
            )
            evidence_level = EvidenceLevel.L3_MODEL_REPLAY.value
            limitations = [
                "Paired synthetic challenge controls prove fault-detection mechanics only; "
                "they do not certify external operational generalization."
            ]
            failure_state = None if suite_all_passed else ClaimState.INVALID_EVALUATION.value

        out_payload: dict[str, Any] = {
            "tool": "fire_challenge",
            "ok": ok_flag,
            "action": "challenge",
            "suite": suite.lower(),
            "offline": offline,
            "all_passed": suite_all_passed,
            "challenges": challenges,
            "bundle_challenge": bundle_challenge,
            "evidence_id": f"challenge-{suite.lower()}-{challenge_kind}",
            "evidence_level": evidence_level,
            "claim_id": claim_id,
            "claim_state": claim_state,
            "claim_text": claim_text,
            "limitations": limitations,
            "checks_not_run": [],
            "failure_state": failure_state,
            "cloud_policy": cloud_policy,
        }
        if targeted_metrics is not None:
            out_payload["metrics"] = targeted_metrics
        return out_payload
    except CloudDispatchBlockedError as exc:
        return _policy_error_payload(
            tool_name="fire_challenge", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc
        )
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_challenge", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


def fire_summarize_suite(
    *,
    runs_dir: str | Path,
    inventory_path: str | Path,
    out_dir: str | Path | None = None,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_summarize_suite``."""
    try:
        cloud_policy = enforce_cloud_dispatch_policy(
            cloud_dispatch_requested=False,
            allow_cloud_dispatch=allow_cloud_dispatch,
            max_cost_usd=max_cost_usd,
        )
        assert_no_vsi_path(str(runs_dir))
        assert_no_vsi_path(str(inventory_path))
        if out_dir is not None:
            assert_no_vsi_path(str(out_dir))

        runs_path = Path(runs_dir)
        inv_path = Path(inventory_path)
        if not runs_path.is_dir():
            raise FileNotFoundError(f"Runs directory does not exist: {runs_path.name}")
        if not inv_path.is_file():
            raise FileNotFoundError(f"Inventory file does not exist: {inv_path.name}")

        target_out = (
            Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="hf_sum_"))
        )
        report = summarize_suite(runs_path, inv_path, target_out)
        report_dict = report.model_dump(mode="json")

        bundle_summaries: list[dict[str, Any]] = []
        # Inventory and contract checks govern summary membership. A structurally
        # intact demo can still be ineligible for the historical suite.
        for row in report.scientific_rows:
            if row.outcome_status != "EVALUATED" or not row.bundle_name:
                continue
            meta = read_firebundle_metadata(runs_path / row.bundle_name)
            bundle_summaries.append(
                {
                    "bundle_name": row.bundle_name,
                    "study_id": row.study_id,
                    "claim_id": row.claim_id,
                    "claim_state": row.claim_state,
                    "evidence_level": row.verifier_reproduced_level,
                    "metrics": meta.get("metrics", {}),
                }
            )

        has_corrupt = bool(report.has_corrupt_or_inconsistent_bundles)
        claim_state = (
            ClaimState.INVALID_EVALUATION.value
            if has_corrupt
            else (
                bundle_summaries[0]["claim_state"]
                if len(bundle_summaries) == 1 and bundle_summaries[0].get("claim_state")
                else ClaimState.INCONCLUSIVE.value
            )
        )
        evidence_level = (
            bundle_summaries[0]["evidence_level"]
            if not has_corrupt and len(bundle_summaries) == 1 and bundle_summaries[0].get("evidence_level")
            else EvidenceLevel.L1_INTEGRITY.value
        )
        claim_text = (
            f"Suite summary ({report.suite}): evaluated={report.evaluated_arm_count}/"
            f"{report.planned_arm_count}, missing={report.missing_arm_count}, "
            f"corrupt={report.corrupt_or_inconsistent_count}."
        )
        return {
            "tool": "fire_summarize_suite",
            "ok": not has_corrupt,
            "action": "summarize_suite",
            "suite": report.suite,
            "out_dir": str(target_out),
            "evidence_id": f"suite-summary-{report.suite}",
            "evidence_level": evidence_level,
            "claim_id": f"suite.{report.suite}.summary",
            "claim_state": claim_state,
            "claim_text": claim_text,
            "planned_arm_count": report.planned_arm_count,
            "evaluated_arm_count": report.evaluated_arm_count,
            "missing_arm_count": report.missing_arm_count,
            "corrupt_or_inconsistent_count": report.corrupt_or_inconsistent_count,
            "has_corrupt_or_inconsistent_bundles": has_corrupt,
            "scientific_rows": report_dict["scientific_rows"],
            "challenge_rows": report_dict["challenge_rows"],
            "error_rows": report_dict["error_rows"],
            "bundle_summaries": bundle_summaries,
            "limitations": list(report.what_this_does_not_show),
            "checks_not_run": [],
            "failure_state": "INTEGRITY_FAILURE" if has_corrupt else None,
            "cloud_policy": cloud_policy,
        }
    except CloudDispatchBlockedError as exc:
        return _policy_error_payload(
            tool_name="fire_summarize_suite", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc
        )
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(
            tool_name="fire_summarize_suite", failure_state="SECURITY_POLICY_BLOCKED", exc=exc
        )


_TOOL_DISPATCH = {
    "fire_discover": fire_discover,
    "fire_run": fire_run,
    "fire_verify": fire_verify,
    "fire_replay": fire_replay,
    "fire_compare": fire_compare,
    "fire_inventory": fire_inventory,
    "fire_challenge": fire_challenge,
    "fire_summarize_suite": fire_summarize_suite,
}


def list_mcp_tools() -> list[dict[str, Any]]:
    """Return all 8 typed MCP tool descriptors."""
    return [dict(spec) for spec in MCP_TOOL_SPECS]


def dispatch_mcp_tool_with_event(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    recorder: DispatchRecorder | list[DispatchEvent] | None = None,
) -> tuple[dict[str, Any], DispatchEvent]:
    """Invoke an MCP tool by name and return ``(payload, DispatchEvent)`` without losing error class."""
    sanitized_args = _sanitize_arguments(arguments)
    handler = _TOOL_DISPATCH.get(tool_name)
    if handler is None:
        err_msg = (
            f"Unknown MCP tool {tool_name!r}; expected one of {sorted(_TOOL_DISPATCH)}."
        )
        payload = {
            "ok": False,
            "tool": tool_name,
            "failure_state": "UNSUPPORTED_TOOL",
            "error": err_msg,
        }
        event = DispatchEvent(
            tool_name=tool_name,
            arguments=sanitized_args,
            result_status="error",
            exit_code=1,
            artifact_ids=[],
            structured_evidence={"tool": tool_name, "error": err_msg},
            error_class=ExecutionErrorClass.UNSUPPORTED_TOOL,
            error_message=err_msg,
        )
        if recorder is not None:
            recorder.append(event)
        return payload, event

    try:
        payload = handler(**dict(arguments))
    except FileNotFoundError as exc:
        err_msg = str(exc)
        payload = {
            "ok": False,
            "tool": tool_name,
            "failure_state": "MISSING_FILE",
            "error": err_msg,
        }
        event = DispatchEvent(
            tool_name=tool_name,
            arguments=sanitized_args,
            result_status="error",
            exit_code=1,
            artifact_ids=[],
            structured_evidence={"tool": tool_name, "error": err_msg},
            error_class=ExecutionErrorClass.MISSING_FILE,
            error_message=err_msg,
        )
        if recorder is not None:
            recorder.append(event)
        return payload, event
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {exc}"
        payload = {
            "ok": False,
            "tool": tool_name,
            "failure_state": "RUNNER_ERROR",
            "error": err_msg,
        }
        event = DispatchEvent(
            tool_name=tool_name,
            arguments=sanitized_args,
            result_status="error",
            exit_code=1,
            artifact_ids=[],
            structured_evidence={"tool": tool_name, "error": err_msg},
            error_class=ExecutionErrorClass.RUNNER_ERROR,
            error_message=err_msg,
        )
        if recorder is not None:
            recorder.append(event)
        return payload, event

    status, exit_code, err_class, err_msg = _classify_payload_status(payload)
    event = DispatchEvent(
        tool_name=tool_name,
        arguments=sanitized_args,
        result_status=status,
        exit_code=exit_code,
        artifact_ids=_extract_artifact_ids(tool_name, payload),
        structured_evidence=_build_structured_evidence(payload),
        error_class=err_class,
        error_message=err_msg,
    )
    if recorder is not None:
        recorder.append(event)
    return payload, event


def dispatch_mcp_tool(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    recorder: DispatchRecorder | list[DispatchEvent] | None = None,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Invoke one of the 8 registered MCP tool handlers by name.

    When ``recorder`` is supplied, records a structured ``DispatchEvent`` for the call.
    """
    if tool_name not in _TOOL_DISPATCH:
        if raise_on_error:
            if recorder is not None:
                _, _ = dispatch_mcp_tool_with_event(tool_name, arguments, recorder=recorder)
            raise KeyError(
                f"Unknown MCP tool {tool_name!r}; expected one of {sorted(_TOOL_DISPATCH)}."
            )
        payload, _ = dispatch_mcp_tool_with_event(tool_name, arguments, recorder=recorder)
        return payload

    payload, event = dispatch_mcp_tool_with_event(tool_name, arguments, recorder=recorder)
    if raise_on_error and event.error_class == ExecutionErrorClass.RUNNER_ERROR:
        raise RuntimeError(event.error_message or f"Tool {tool_name} failed.")
    return payload


def _resolve_mcp_server_class() -> Any:
    """Resolve ``MCPServer`` (MCP SDK v2+) with fallback to ``FastMCP`` (MCP SDK v1)."""
    for module_name, attr_name in (
        ("mcp.server.mcpserver", "MCPServer"),
        ("mcp.server", "MCPServer"),
        ("mcp.server.fastmcp", "FastMCP"),
    ):
        try:
            mod = importlib.import_module(module_name)
            cls = getattr(mod, attr_name, None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    raise ImportError(
        "Optional dependency 'mcp>=1.2' is not installed. "
        "Install with `uv sync --extra mcp` or invoke dispatch_mcp_tool() directly."
    )


def create_mcp_server(*, server_name: str = "honua-fire-mcp") -> Any:
    """Bind all 8 tool handlers onto MCP v2 ``MCPServer`` (or v1 ``FastMCP``) when installed."""
    server_cls = _resolve_mcp_server_class()
    server = server_cls(server_name)
    for fn in (
        fire_discover,
        fire_run,
        fire_verify,
        fire_replay,
        fire_compare,
        fire_inventory,
        fire_challenge,
        fire_summarize_suite,
    ):
        server.tool()(fn)
    return server
