"""Thin 5-tool MCP server interface for honua-fire (discover, run, verify, replay, compare).

Preserves exact core ``claims.json`` wording, ``L1-L5`` evidence levels/IDs,
``checks_not_run``, limitations, and failure states UNCHANGED. Enforces
``allow_cloud_dispatch=False`` by default (requiring explicit positive
``max_cost_usd`` if enabled) and routes all supplied URLs through
``honua_fire.security.netguard``.

Works cleanly with zero runtime dependency on the optional ``mcp`` extra, while
providing ``create_mcp_server()`` to bind all 5 tools onto ``mcp.server.fastmcp.FastMCP``
when the optional ``mcp`` extra is installed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from honua_fire.contracts import ClaimState, EvidenceLevel
from honua_fire.interfaces.honua_gp import (
    CloudDispatchBlockedError,
    _validate_remote_urls_if_any,
    run_core_compare,
    run_core_discover,
    run_core_evaluate,
    run_core_replay,
    run_core_verify,
)
from honua_fire.security.netguard import NetworkPolicyError, SecurityError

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
                "bbox_wgs84": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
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
            "recomputation, returning verbatim claims, evidence_level, and failure_state."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["bundle_path"],
            "properties": {
                "bundle_path": {"type": "string"},
                "bbox_wgs84": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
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
                "mode": {"type": "string", "enum": ["cached-inputs", "archived-predictions"], "default": "cached-inputs"},
                "offline": {"type": "boolean", "default": True},
                "receipt_out": {"type": "string"},
                "actor": {"type": "string", "default": "author_self_replay"},
                "bbox_wgs84": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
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
                "bbox_wgs84": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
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
        return _policy_error_payload(tool_name="fire_discover", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc)
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(tool_name="fire_discover", failure_state="SECURITY_POLICY_BLOCKED", exc=exc)


def fire_run(
    *,
    study_id: str = "E5_MINI",
    faulty: bool = False,
    out_dir: str | Path | None = None,
    bbox_wgs84: Sequence[float] | None = None,
    cloud_dispatch_requested: bool = False,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
    estimated_cost_usd: float | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_run``."""
    try:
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
        return _policy_error_payload(tool_name="fire_run", failure_state="CLOUD_DISPATCH_BLOCKED", exc=exc)
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(tool_name="fire_run", failure_state="SECURITY_POLICY_BLOCKED", exc=exc)


def fire_verify(
    *,
    bundle_path: str | Path,
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """MCP tool handler: ``fire_verify``."""
    try:
        res = run_core_verify(bundle_path=bundle_path, bbox_wgs84=bbox_wgs84)
        return {"tool": "fire_verify", **res}
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(tool_name="fire_verify", failure_state="SECURITY_POLICY_BLOCKED", exc=exc)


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
        return {"tool": "fire_replay", **res}
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(tool_name="fire_replay", failure_state="SECURITY_POLICY_BLOCKED", exc=exc)
    except ValueError as exc:
        return _policy_error_payload(tool_name="fire_replay", failure_state="REPLAY_REFUSED", exc=exc)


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
        return {"tool": "fire_compare", **res}
    except (NetworkPolicyError, SecurityError) as exc:
        return _policy_error_payload(tool_name="fire_compare", failure_state="SECURITY_POLICY_BLOCKED", exc=exc)


_TOOL_DISPATCH = {
    "fire_discover": fire_discover,
    "fire_run": fire_run,
    "fire_verify": fire_verify,
    "fire_replay": fire_replay,
    "fire_compare": fire_compare,
}


def list_mcp_tools() -> list[dict[str, Any]]:
    """Return the 5 MCP tool descriptors."""
    return [dict(spec) for spec in MCP_TOOL_SPECS]


def dispatch_mcp_tool(tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Invoke one of the 5 registered MCP tool handlers by name."""
    handler = _TOOL_DISPATCH.get(tool_name)
    if handler is None:
        raise KeyError(f"Unknown MCP tool {tool_name!r}; expected one of {sorted(_TOOL_DISPATCH)}.")
    return handler(**dict(arguments))


def create_mcp_server(*, server_name: str = "honua-fire-mcp") -> Any:
    """Bind all 5 tool handlers onto ``FastMCP`` when the optional ``mcp`` extra is installed."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'mcp>=1.2' is not installed. "
            "Install with `uv sync --extra mcp` or invoke dispatch_mcp_tool() directly."
        ) from exc

    server = FastMCP(server_name)
    server.tool()(fire_discover)
    server.tool()(fire_run)
    server.tool()(fire_verify)
    server.tool()(fire_replay)
    server.tool()(fire_compare)
    return server
