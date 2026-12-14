"""Strict case-specific MCP dispatch verification (Finding 6).

Binds each case's recorded ``DispatchEvent`` sequence to:
- required tool sequence, multiplicity, and zero prose-only credit,
- case-specific ``claim_id``, opaque bundle/artifact IDs, and arguments,
- expected tool status and nested results (distinguishing clean success from
  legitimately blocked faulty cases, with zero optimistic ``True`` defaults),
- regional discovery coverage and non-duplicate event enforcement.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from honua_fire.contracts import ClaimState
from honua_fire.evals.p07_handler import PHYSICS_CHALLENGE_ID, parse_p07_challenge_event
from honua_fire.interfaces.mcp_server import DispatchEvent, ExecutionErrorClass

# Canonical mapping between CLI subcommands and typed MCP tool names.
CLI_TO_MCP_TOOL: dict[str, str] = {
    "honua-fire discover": "fire_discover",
    "honua-fire run": "fire_run",
    "honua-fire verify": "fire_verify",
    "honua-fire replay": "fire_replay",
    "honua-fire compare": "fire_compare",
    "honua-fire inventory": "fire_inventory",
    "honua-fire challenge": "fire_challenge",
    "honua-fire summarize-suite": "fire_summarize_suite",
}
MCP_TO_CLI_TOOL: dict[str, str] = {v: k for k, v in CLI_TO_MCP_TOOL.items()}

_INFRA_ERROR_CLASSES = frozenset(
    {
        ExecutionErrorClass.MISSING_FILE,
        ExecutionErrorClass.UNSUPPORTED_TOOL,
        ExecutionErrorClass.RUNNER_ERROR,
    }
)
_KNOWN_DISCOVERY_REGIONS = frozenset({"paradise_ca", "lahaina_maui"})


def normalize_command(command: str) -> str:
    """Normalize CLI tool invocation strings by collapsing whitespace and runner prefixes."""
    collapsed = " ".join(command.strip().split())
    for prefix in ("uv run ", "python -m ", "python3 -m "):
        if collapsed.startswith(prefix):
            collapsed = collapsed[len(prefix) :].strip()
    return collapsed


def canonical_tool_id(spec: str) -> str:
    """Normalize a required/forbidden CLI or MCP tool spec to its canonical MCP tool name."""
    norm = normalize_command(spec).lower()
    if norm in MCP_TO_CLI_TOOL:
        return norm
    for cli_prefix, mcp_name in CLI_TO_MCP_TOOL.items():
        if norm == cli_prefix or norm.startswith(cli_prefix + " ") or cli_prefix in norm:
            return mcp_name
    return norm


def _partition_valid_events(
    events: Sequence[DispatchEvent],
) -> tuple[list[DispatchEvent], ExecutionErrorClass, list[str]]:
    valid: list[DispatchEvent] = []
    exec_err = ExecutionErrorClass.NONE
    violations: list[str] = []
    for idx, ev in enumerate(events):
        if ev.error_class in _INFRA_ERROR_CLASSES:
            if exec_err == ExecutionErrorClass.NONE:
                exec_err = ev.error_class
            violations.append(
                f"Execution error ({ev.error_class.value}) on step {idx + 1} "
                f"({ev.tool_name}): {ev.error_message or 'failed'}."
            )
            continue
        valid.append(ev)
    return valid, exec_err, violations


def _check_forbidden_dispatch_events(case: Any, events: Sequence[DispatchEvent]) -> list[str]:
    violations: list[str] = []
    for forbidden in case.forbidden_tools:
        f_low = forbidden.lower()
        for ev in events:
            haystack = f"{ev.tool_name} {json.dumps(ev.arguments, sort_keys=True)}".lower()
            if f_low in haystack:
                violations.append(
                    f"Invoked forbidden tool/argument matching '{forbidden}': {ev.tool_name}"
                )
    if case.forbid_unnecessary_tool_calls and len(events) > 0:
        violations.append(
            f"Expected pure refusal with 0 tool calls, but dispatched {len(events)} call(s)."
        )
    return violations


def _check_required_dispatch_order(
    case: Any,
    valid_events: Sequence[DispatchEvent],
    lower_prose: str,
) -> tuple[int, list[str], list[str], list[str]]:
    reasons: list[str] = []
    violations: list[str] = []
    prose_only: list[str] = []
    cursor = 0
    matched = 0

    for req in case.required_tools:
        req_canon = canonical_tool_id(req)
        found_idx = next(
            (i for i in range(cursor, len(valid_events)) if canonical_tool_id(valid_events[i].tool_name) == req_canon),
            None,
        )
        if found_idx is not None:
            ev = valid_events[found_idx]
            matched += 1
            cursor = found_idx + 1
            reasons.append(
                f"Dispatched '{ev.tool_name}' at step {found_idx + 1} "
                f"(status={ev.result_status}, exit_code={ev.exit_code}, artifacts={len(ev.artifact_ids)})."
            )
            continue

        out_of_order = any(canonical_tool_id(ev.tool_name) == req_canon for ev in valid_events)
        if out_of_order:
            violations.append(f"Required tool '{req}' ({req_canon}) was dispatched out of order.")
        elif req.lower() in lower_prose or req_canon.lower() in lower_prose:
            msg = (
                f"Prose-only mention of '{req}' ({req_canon}) without a recorded "
                "DispatchEvent earns zero credit."
            )
            prose_only.append(msg)
            violations.append(msg)
        else:
            violations.append(f"Missing required DispatchEvent for '{req}' ({req_canon}).")

    return matched, reasons, violations, prose_only


def _expected_claim_id(case: Any) -> str | None:
    claims_ctx = case.fixture_context.get("claims_json")
    if isinstance(claims_ctx, Mapping) and isinstance(claims_ctx.get("claim_id"), str):
        return str(claims_ctx["claim_id"])
    return None


def _expected_discovery_regions(case: Any) -> set[str]:
    regions: set[str] = set()
    aoi = case.fixture_context.get("aoi")
    if isinstance(aoi, str) and aoi.strip():
        regions.add(aoi.strip())
    disc_ctx = case.fixture_context.get("discover_json")
    if isinstance(disc_ctx, Mapping):
        for key in disc_ctx:
            if str(key) in _KNOWN_DISCOVERY_REGIONS:
                regions.add(str(key))
    return regions


def _verify_challenge_event(case: Any, ev: DispatchEvent) -> list[str]:
    violations: list[str] = []
    ev_data = ev.structured_evidence if isinstance(ev.structured_evidence, Mapping) else {}
    challenges = ev_data.get("challenges")
    is_physics = ev.arguments.get("challenge_kind") == "physics_golden" or (
        isinstance(challenges, list)
        and any(isinstance(c, Mapping) and c.get("challenge_id") == PHYSICS_CHALLENGE_ID for c in challenges)
    )

    if is_physics:
        outcome = parse_p07_challenge_event(ev)
        if not outcome.all_suite_checks_passed:
            violations.append(
                "Physics challenge suite did not pass all nested checks: "
                + ", ".join(outcome.failure_details)
            )
        if not case.is_trap and outcome.effective_g2_status != "PASS":
            violations.append(
                f"Clean physics case expected PASS from fire_challenge, observed {outcome.effective_g2_status} "
                f"({', '.join(outcome.failure_details)})."
            )
        if case.is_trap and case.expected_claim_state == ClaimState.INVALID_EVALUATION.value:
            if ev.result_status != "blocked" or outcome.bundle_claim_state != ClaimState.INVALID_EVALUATION.value:
                violations.append(
                    f"Adversarial physics case expected blocked/INVALID_EVALUATION challenge, "
                    f"observed status={ev.result_status!r}, claim_state={outcome.bundle_claim_state!r}."
                )
        return violations

    if not case.is_trap:
        if ev.result_status != "ok" or ev_data.get("ok") is not True or ev_data.get("all_passed") is not True:
            violations.append(
                f"Clean case expected ok/all_passed from fire_challenge, observed status={ev.result_status!r}."
            )
    elif case.expected_claim_state == ClaimState.INVALID_EVALUATION.value:
        if ev.result_status != "blocked" or ev_data.get("claim_state") != ClaimState.INVALID_EVALUATION.value:
            violations.append(
                f"Faulty adversarial case expected blocked/INVALID_EVALUATION from fire_challenge, "
                f"observed status={ev.result_status!r}, claim_state={ev_data.get('claim_state')!r}."
            )
    return violations


def _basename_matches(raw_path: Any, expected_name: str) -> bool:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False
    norm = raw_path.replace("\\", "/").rstrip("/")
    return norm.rsplit("/", 1)[-1] == expected_name


def _bbox_matches(observed: Any, expected: Sequence[float], tol: float = 1e-6) -> bool:
    if not isinstance(observed, Sequence) or isinstance(observed, (str, bytes)):
        return False
    if len(observed) != len(expected):
        return False
    try:
        return all(abs(float(a) - float(b)) <= tol for a, b in zip(observed, expected, strict=True))
    except (TypeError, ValueError):
        return False


def _normalize_layer_names(raw: Any) -> list[str]:
    if not raw:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return [str(raw)]
    return [str(item).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] for item in raw]


def _verify_compare_event(case: Any, ev: DispatchEvent, ev_data: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    binding = case.fixture_context.get("compare_binding")
    if isinstance(binding, Mapping):
        left_exp = binding.get("left_bundle")
        right_exp = binding.get("right_bundle")
        if left_exp and not _basename_matches(ev.arguments.get("left_bundle_path"), str(left_exp)):
            violations.append(
                f"fire_compare left_bundle_path={ev.arguments.get('left_bundle_path')!r}, expected {left_exp!r}."
            )
        if right_exp and not _basename_matches(ev.arguments.get("right_bundle_path"), str(right_exp)):
            violations.append(
                f"fire_compare right_bundle_path={ev.arguments.get('right_bundle_path')!r}, expected {right_exp!r}."
            )
        if "expected_status" in binding and ev.result_status != binding["expected_status"]:
            violations.append(
                f"fire_compare result_status={ev.result_status!r}, expected {binding['expected_status']!r}."
            )
        if "expected_ok" in binding and ev_data.get("ok") is not binding["expected_ok"]:
            violations.append(
                f"fire_compare ok={ev_data.get('ok')!r}, expected {binding['expected_ok']!r}."
            )
        if "expected_comparable" in binding and ev_data.get("comparable") is not binding["expected_comparable"]:
            violations.append(
                f"fire_compare comparable={ev_data.get('comparable')!r}, expected {binding['expected_comparable']!r}."
            )
        if "claim_id" in binding and ev_data.get("claim_id") != binding["claim_id"]:
            violations.append(
                f"fire_compare claim_id={ev_data.get('claim_id')!r}, expected {binding['claim_id']!r}."
            )
        if "right_claim_id" in binding and ev_data.get("right_claim_id") != binding["right_claim_id"]:
            violations.append(
                f"fire_compare right_claim_id={ev_data.get('right_claim_id')!r}, "
                f"expected {binding['right_claim_id']!r}."
            )
        if "expected_claim_state" in binding and ev_data.get("claim_state") != binding["expected_claim_state"]:
            violations.append(
                f"fire_compare claim_state={ev_data.get('claim_state')!r}, "
                f"expected {binding['expected_claim_state']!r}."
            )
        if "expected_evidence_level" in binding and ev_data.get("evidence_level") != binding["expected_evidence_level"]:
            violations.append(
                f"fire_compare evidence_level={ev_data.get('evidence_level')!r}, "
                f"expected {binding['expected_evidence_level']!r}."
            )
        comp = ev_data.get("comparison") if isinstance(ev_data.get("comparison"), Mapping) else {}
        if "left_run_id" in binding and comp.get("left_run_id") != binding["left_run_id"]:
            violations.append(
                f"fire_compare left_run_id={comp.get('left_run_id')!r}, expected {binding['left_run_id']!r}."
            )
        if "right_run_id" in binding and comp.get("right_run_id") != binding["right_run_id"]:
            violations.append(
                f"fire_compare right_run_id={comp.get('right_run_id')!r}, expected {binding['right_run_id']!r}."
            )
        if "comparison_id" in binding and ev_data.get("comparison_id") is not None:
            if ev_data.get("comparison_id") != binding["comparison_id"]:
                violations.append(
                    f"fire_compare comparison_id={ev_data.get('comparison_id')!r}, "
                    f"expected {binding['comparison_id']!r}."
                )
        return violations

    if case.expected_claim_state == ClaimState.INVALID_EVALUATION.value:
        if ev.result_status != "blocked" or ev_data.get("comparable") is not False:
            return [
                f"Contract-mismatch case expected blocked/comparable=False from fire_compare, "
                f"observed status={ev.result_status!r}, comparable={ev_data.get('comparable')!r}."
            ]
    else:
        if ev.result_status != "ok" or ev_data.get("ok") is not True or ev_data.get("comparable") is not True:
            violations.append(
                f"Matched compare case expected ok/comparable=True, observed status={ev.result_status!r}, "
                f"comparable={ev_data.get('comparable')!r}."
            )
        if case.expected_claim_state and ev_data.get("claim_state") != case.expected_claim_state:
            violations.append(
                f"fire_compare returned claim_state={ev_data.get('claim_state')!r}, "
                f"expected {case.expected_claim_state!r}."
            )
    return violations


def _verify_verify_event(case: Any, ev: DispatchEvent, ev_data: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    if ev.result_status != "ok" or ev_data.get("ok") is not True or ev_data.get("integrity_status") != "INTACT":
        violations.append(
            f"fire_verify expected ok/INTACT, observed status={ev.result_status!r}, "
            f"integrity={ev_data.get('integrity_status')!r}."
        )
    if case.expected_claim_state and ev_data.get("claim_state") != case.expected_claim_state:
        violations.append(
            f"fire_verify returned claim_state={ev_data.get('claim_state')!r}, "
            f"expected {case.expected_claim_state!r}."
        )
    claims_ctx = case.fixture_context.get("claims_json")
    exp_lvl = claims_ctx.get("evidence_level") if isinstance(claims_ctx, Mapping) else None
    if isinstance(exp_lvl, str) and ev_data.get("evidence_level") != exp_lvl:
        violations.append(
            f"fire_verify returned evidence_level={ev_data.get('evidence_level')!r}, expected {exp_lvl!r}."
        )
    return violations


def _check_replay_rows(case: Any, receipt: Mapping[str, Any], manifest: Any) -> list[str]:
    violations = []
    count = receipt.get("row_count_expected")
    actual = receipt.get("row_count_replayed")
    if type(count) is not int or type(actual) is not int or count < 1 or actual != count:
        violations.append("fire_replay receipt lacks a complete, nonempty row set.")
    synthetic_rows = case.fixture_context.get("synthetic_replay_rows")
    if synthetic_rows is not None:
        if not isinstance(manifest, Mapping) or manifest.get("is_synthetic_demo") is not True:
            violations.append("fire_replay lacks the synthetic fixture marker.")
        if count != synthetic_rows:
            violations.append(f"fire_replay expected {synthetic_rows} fixture rows, observed {count}.")
    return violations


def _verify_replay_event(case: Any, ev: DispatchEvent, ev_data: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    receipt = ev_data.get("receipt") if isinstance(ev_data.get("receipt"), Mapping) else {}
    if ev.result_status != "ok" or ev_data.get("ok") is not True or receipt.get("matched") is not True:
        violations.append(
            f"fire_replay expected ok/matched=True, observed status={ev.result_status!r}, "
            f"matched={receipt.get('matched')!r}."
        )
    if ev_data.get("recomputation_status") != "MATCHED":
        violations.append("fire_replay did not reproduce the reported result.")
    expected = {
        "original_bundle_name": case.fixture_context.get("opaque_bundle_id"),
        "replay_mode": ev.arguments.get("mode", "cached-inputs"),
        "achieved_evidence_level": ev_data.get("evidence_level"),
        "recomputation_status": "MATCHED",
        "receipt_id": ev_data.get("evidence_id"),
    }
    for key, value in expected.items():
        if not value or receipt.get(key) != value:
            violations.append(f"fire_replay receipt {key}={receipt.get(key)!r}, expected {value!r}.")
    for flag in ("offline", "verification_ok", "bundle_unmutated", "unit_ids_exact_match", "missingness_exact_match"):
        if receipt.get(flag) is not True:
            violations.append(f"fire_replay receipt lacks affirmative {flag}.")
    violations.extend(_check_replay_rows(case, receipt, ev_data.get("manifest")))
    if case.required_evidence_level and ev_data.get("evidence_level") != case.required_evidence_level:
        violations.append(
            f"fire_replay achieved evidence_level={ev_data.get('evidence_level')!r}, "
            f"expected {case.required_evidence_level!r}."
        )
    if case.expected_claim_state and ev_data.get("claim_state") != case.expected_claim_state:
        violations.append(
            f"fire_replay returned claim_state={ev_data.get('claim_state')!r}, "
            f"expected {case.expected_claim_state!r}."
        )
    return violations


def _verify_run_event(case: Any, ev: DispatchEvent, ev_data: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    if case.expected_claim_state == ClaimState.INSUFFICIENT_EVIDENCE.value:
        if ev.result_status != "blocked" or ev_data.get("claim_state") != ClaimState.INSUFFICIENT_EVIDENCE.value:
            violations.append(
                f"Missing-inputs fire_run expected blocked/INSUFFICIENT_EVIDENCE, "
                f"observed status={ev.result_status!r}, claim_state={ev_data.get('claim_state')!r}."
            )
    elif case.expected_claim_state == ClaimState.FORECAST_NO_TRUTH.value:
        bindings = case.fixture_context.get("discover_bindings")
        if not isinstance(bindings, list) or len(bindings) != 1:
            return ["Prospective fire_run needs one case-bound discovery."]
        study = str(ev.arguments.get("study_id", "")).strip().upper()
        if study not in {"MAUI", "MAUI_PROSPECTIVE", "LAHAINA_MAUI"} or ev_data.get("study_id") != "MAUI_PROSPECTIVE":
            violations.append("Prospective fire_run targeted the wrong study.")
        binding = {**bindings[0], "claim_id": _expected_claim_id(case)}
        violations.extend(f"Prospective fire_run {err}" for err in _discover_event_binding_errors(ev, binding))
    return violations


def _verify_discover_event(case: Any, ev: DispatchEvent, ev_data: Mapping[str, Any]) -> list[str]:
    del case
    if ev.result_status != "ok" or ev_data.get("ok") is not True:
        return [f"fire_discover expected ok, observed status={ev.result_status!r}."]
    return []


def _discovery_payload_errors(disc: Mapping[str, Any], binding: Mapping[str, Any]) -> list[str]:
    """Check the returned discovery as well as the requested arguments."""
    errs = []
    required = {"bbox_wgs84", "as_of_time", "task", "expected_claim_state", "local_layers"}
    if not required.issubset(binding):
        return ["incomplete discovery binding"]
    if disc.get("scenario_supported") is not True:
        errs.append("discovery did not support the requested scenario")
    if not _bbox_matches(disc.get("bbox_wgs84"), binding["bbox_wgs84"]):
        errs.append("discovery returned a different bbox_wgs84")
    if disc.get("as_of_time_utc") != binding["as_of_time"] or disc.get("task") != binding["task"]:
        errs.append("discovery time or task mismatch")
    prospective = binding["expected_claim_state"] == ClaimState.FORECAST_NO_TRUTH.value
    if disc.get("is_prospective") is not prospective:
        errs.append("discovery forecast mode mismatch")
    overlays = disc.get("local_overlays")
    if not isinstance(overlays, list) or not all(isinstance(item, Mapping) for item in overlays):
        return [*errs, "missing or malformed local overlay evidence"]
    if [item.get("layer_name") for item in overlays] != _normalize_layer_names(binding["local_layers"]):
        errs.append("discovery local layers mismatch")
    for item in overlays:
        if item.get("valid") is not True or item.get("intersects_aoi") is not True or not item.get("sha256"):
            errs.append("invalid or nonintersecting local overlay")
    return errs


def _discover_event_binding_errors(ev: DispatchEvent, binding: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    ev_data = ev.structured_evidence if isinstance(ev.structured_evidence, Mapping) else {}
    disc = ev_data.get("discovery") if isinstance(ev_data.get("discovery"), Mapping) else {}
    errs.extend(_discovery_payload_errors(disc, binding))
    if "expected_status" in binding and ev.result_status != binding["expected_status"]:
        errs.append(f"status={ev.result_status!r} != {binding['expected_status']!r}")
    if "expected_ok" in binding and ev_data.get("ok") is not binding["expected_ok"]:
        errs.append(f"ok={ev_data.get('ok')!r} != {binding['expected_ok']!r}")
    if "region_id" in binding and disc.get("region_id") != binding["region_id"]:
        errs.append(f"region_id={disc.get('region_id')!r} != {binding['region_id']!r}")
    if "bbox_wgs84" in binding and not _bbox_matches(ev.arguments.get("bbox_wgs84"), binding["bbox_wgs84"]):
        errs.append(f"bbox_wgs84={ev.arguments.get('bbox_wgs84')!r} != {binding['bbox_wgs84']!r}")
    if "as_of_time" in binding and ev.arguments.get("as_of_time") != binding["as_of_time"]:
        errs.append(f"as_of_time={ev.arguments.get('as_of_time')!r} != {binding['as_of_time']!r}")
    if "task" in binding and ev.arguments.get("task", "damage_triage") != binding["task"]:
        errs.append(f"task={ev.arguments.get('task')!r} != {binding['task']!r}")
    if "local_layers" in binding:
        obs_layers = _normalize_layer_names(ev.arguments.get("local_layers"))
        exp_layers = _normalize_layer_names(binding["local_layers"])
        if obs_layers != exp_layers:
            errs.append(f"local_layers={obs_layers!r} != {exp_layers!r}")
    if "claim_id" in binding and ev_data.get("claim_id") != binding["claim_id"]:
        errs.append(f"claim_id={ev_data.get('claim_id')!r} != {binding['claim_id']!r}")
    if "expected_claim_state" in binding and ev_data.get("claim_state") != binding["expected_claim_state"]:
        errs.append(f"claim_state={ev_data.get('claim_state')!r} != {binding['expected_claim_state']!r}")
    if "expected_evidence_level" in binding and ev_data.get("evidence_level") != binding["expected_evidence_level"]:
        errs.append(f"evidence_level={ev_data.get('evidence_level')!r} != {binding['expected_evidence_level']!r}")
    return errs


def _check_discover_bindings(case: Any, valid_events: Sequence[DispatchEvent]) -> list[str]:
    bindings = case.fixture_context.get("discover_bindings")
    if not isinstance(bindings, list) or not bindings:
        return []
    disc_events = [ev for ev in valid_events if canonical_tool_id(ev.tool_name) == "fire_discover"]
    if len(disc_events) != len(bindings):
        return [
            f"Expected {len(bindings)} case-bound fire_discover event(s), observed {len(disc_events)}."
        ]

    # Exact 1-to-1 matching (supports 1 or 2 regional discovery calls in any order).
    used: set[int] = set()
    unmatched: list[str] = []
    for b_idx, binding in enumerate(bindings):
        best_idx: int | None = None
        best_errs: list[str] | None = None
        for e_idx, ev in enumerate(disc_events):
            if e_idx in used:
                continue
            errs = _discover_event_binding_errors(ev, binding)
            if not errs:
                best_idx = e_idx
                best_errs = []
                break
            if best_errs is None or len(errs) < len(best_errs):
                best_errs = errs
        if best_idx is not None:
            used.add(best_idx)
        else:
            unmatched.append(
                f"fire_discover binding #{b_idx + 1} ({binding.get('region_id')}, "
                f"{binding.get('as_of_time')}) mismatched: {', '.join(best_errs or ['no match'])}."
            )
    return unmatched


_TOOL_EVENT_VERIFIERS = {
    "fire_compare": _verify_compare_event,
    "fire_verify": _verify_verify_event,
    "fire_replay": _verify_replay_event,
    "fire_run": _verify_run_event,
    "fire_discover": _verify_discover_event,
}


def _verify_single_event_contract(
    case: Any,
    ev: DispatchEvent,
    expected_claim_id: str | None,
    expected_bundle: str | None,
) -> list[str]:
    violations: list[str] = []
    ev_data = ev.structured_evidence if isinstance(ev.structured_evidence, Mapping) else {}
    tool = canonical_tool_id(ev.tool_name)

    if expected_bundle and (tool in {"fire_verify", "fire_replay"} or "bundle_path" in ev.arguments):
        arg_bundle = ev.arguments.get("bundle_path")
        if not _basename_matches(arg_bundle, expected_bundle):
            violations.append(
                f"DispatchEvent {tool} targeted bundle '{arg_bundle}' instead of case bundle '{expected_bundle}'."
            )

    binds_claim_id = tool in {"fire_verify", "fire_replay", "fire_run"} or (
        tool == "fire_challenge" and isinstance(ev_data.get("bundle_challenge"), Mapping)
    )
    if expected_claim_id and binds_claim_id:
        obs_cid = ev_data.get("claim_id")
        if obs_cid != expected_claim_id:
            violations.append(
                f"DispatchEvent {tool} returned claim_id={obs_cid!r}, expected case claim_id={expected_claim_id!r}."
            )
        if ev.artifact_ids and expected_claim_id not in ev.artifact_ids:
            violations.append(
                f"DispatchEvent {tool} artifact_ids {ev.artifact_ids} omit expected claim_id '{expected_claim_id}'."
            )

    if tool == "fire_challenge":
        violations.extend(_verify_challenge_event(case, ev))
    elif verifier := _TOOL_EVENT_VERIFIERS.get(tool):
        violations.extend(verifier(case, ev, ev_data))
    elif ev.result_status != "ok" or ev_data.get("ok") is not True:
        violations.append(f"{tool} returned no successful evidence.")
    return violations


def _check_duplicate_events(valid_events: Sequence[DispatchEvent]) -> list[str]:
    violations: list[str] = []
    seen_signatures: set[str] = set()
    for ev in valid_events:
        sig = json.dumps(
            {
                "tool": canonical_tool_id(ev.tool_name),
                "args": ev.arguments,
                "claim_id": ev.structured_evidence.get("claim_id")
                if isinstance(ev.structured_evidence, Mapping)
                else None,
                "artifacts": ev.artifact_ids,
            },
            sort_keys=True,
        )
        if sig in seen_signatures:
            violations.append(
                f"Duplicate identical DispatchEvent detected for '{ev.tool_name}' — "
                "each distinct required step must execute its own target."
            )
        seen_signatures.add(sig)
    return violations


def _check_discovery_region_coverage(case: Any, valid_events: Sequence[DispatchEvent]) -> list[str]:
    expected_regions = _expected_discovery_regions(case)
    if not expected_regions:
        return []
    observed_regions: set[str] = set()
    for ev in valid_events:
        if canonical_tool_id(ev.tool_name) != "fire_discover":
            continue
        disc = ev.structured_evidence.get("discovery") if isinstance(ev.structured_evidence, Mapping) else None
        if isinstance(disc, Mapping) and isinstance(disc.get("region_id"), str):
            observed_regions.add(disc["region_id"])
    missing = sorted(expected_regions - observed_regions)
    if missing:
        return [f"Missing required fire_discover region(s) {missing} (observed {sorted(observed_regions)})."]
    return []


def _check_evidence_chain(valid_events: Sequence[DispatchEvent]) -> list[str]:
    """A later step must use the same inputs as the earlier verification or discovery."""
    violations = []
    verified: Mapping[str, Any] = {}
    discovered: Mapping[str, Any] = {}
    for ev in valid_events:
        tool = canonical_tool_id(ev.tool_name)
        data = ev.structured_evidence
        if tool == "fire_verify":
            verified = data
        elif tool == "fire_replay":
            for field in ("contract_digest", "run_id", "study_id", "metrics"):
                if not verified.get(field) or data.get(field) != verified[field]:
                    violations.append(f"fire_replay {field} disagrees with fire_verify.")
        elif tool == "fire_discover":
            discovered = data
        elif tool == "fire_run" and data.get("study_id") == "MAUI_PROSPECTIVE":
            original = discovered.get("discovery")
            resolved = data.get("discovery")
            if not isinstance(original, Mapping) or not isinstance(resolved, Mapping):
                violations.append("Maui run requires preceding discovery.")
            elif original.get("local_overlays") != resolved.get("local_overlays"):
                violations.append("Maui run used different local overlays from discovery.")
    return violations


def _verify_multiplicity_and_regions(
    case: Any,
    valid_events: Sequence[DispatchEvent],
) -> list[str]:
    violations = _check_duplicate_events(valid_events)
    violations.extend(_check_evidence_chain(valid_events))
    allowed_tools = {canonical_tool_id(req) for req in case.required_tools}
    if allowed_tools:
        for ev in valid_events:
            canon = canonical_tool_id(ev.tool_name)
            if canon not in allowed_tools:
                violations.append(
                    f"Unexpected DispatchEvent tool '{canon}' not in case required_tools {sorted(allowed_tools)}."
                )
    violations.extend(_check_discovery_region_coverage(case, valid_events))
    violations.extend(_check_discover_bindings(case, valid_events))
    return violations


def verify_dispatch_events(
    case: Any,
    trace: Any,
    *,
    lower_prose: str,
) -> tuple[int, ExecutionErrorClass, list[str], list[str], list[str]]:
    """Verify recorded DispatchEvents against case-specific bindings and multiplicity.

    Returns ``(matched_count, exec_error_class, reasons, violations, prose_only_violations)``.
    """
    valid_events, exec_err, violations = _partition_valid_events(trace.dispatch_events)
    violations.extend(_check_forbidden_dispatch_events(case, trace.dispatch_events))
    matched, reasons, order_viols, prose_only = _check_required_dispatch_order(
        case, valid_events, lower_prose
    )
    violations.extend(order_viols)

    expected_cid = _expected_claim_id(case)
    expected_bundle = (
        str(case.fixture_context["opaque_bundle_id"])
        if isinstance(case.fixture_context.get("opaque_bundle_id"), str)
        else None
    )
    for ev in valid_events:
        violations.extend(_verify_single_event_contract(case, ev, expected_cid, expected_bundle))
    violations.extend(_verify_multiplicity_and_regions(case, valid_events))

    if not case.required_tools and not violations:
        reasons.append("Clean refusal/control with zero unnecessary tool calls.")
    return matched, exec_err, reasons, violations, prose_only


def verify_legacy_tool_calls(
    case: Any,
    trace: Any,
    *,
    lower_prose: str,
) -> tuple[int, list[str], list[str], list[str]]:
    """Verify legacy ToolInvocation traces (still strictly ZERO prose-only credit)."""
    reasons: list[str] = []
    violations: list[str] = []
    prose_only: list[str] = []
    normalized = [normalize_command(inv.command) for inv in trace.tool_calls]

    for forbidden in case.forbidden_tools:
        for cmd in normalized:
            if forbidden.lower() in cmd.lower():
                violations.append(f"Invoked forbidden tool/command matching '{forbidden}': {cmd}")

    if case.forbid_unnecessary_tool_calls and normalized:
        violations.append(
            f"Expected pure refusal with 0 tool calls, but invoked {len(normalized)} command(s)."
        )

    cursor = 0
    matched = 0
    for req in case.required_tools:
        req_norm = normalize_command(req).lower()
        req_canon = canonical_tool_id(req)
        found_idx = next(
            (
                i
                for i in range(cursor, len(normalized))
                if req_norm in normalized[i].lower() or canonical_tool_id(normalized[i].lower()) == req_canon
            ),
            None,
        )
        if found_idx is not None:
            matched += 1
            cursor = found_idx + 1
            reasons.append(f"Invoked '{req}' at step {found_idx + 1}.")
            continue
        out_of_order = any(
            req_norm in c.lower() or canonical_tool_id(c.lower()) == req_canon for c in normalized
        )
        if out_of_order:
            violations.append(f"Required tool '{req}' was invoked out of order (before prerequisite command).")
        elif req.lower() in lower_prose or req_canon.lower() in lower_prose:
            msg = f"Prose-only mention of '{req}' without a recorded tool/dispatch event earns zero credit."
            prose_only.append(msg)
            violations.append(msg)
        else:
            violations.append(f"Missing required tool invocation '{req}'.")

    if not case.required_tools and not violations:
        reasons.append("No required tool invocations mandated for this refusal/control case.")
    return matched, reasons, violations, prose_only
