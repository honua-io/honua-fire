"""Strict structured-verdict schema, deterministic template renderer, and RLVR verifier.

Replaces brittle free-prose regex grading with:
1. Frozen Pydantic ``AgentVerdictPayload`` (``extra="forbid"``) parsed strictly with
   zero trailing/leading free prose allowed (closing prose-smuggling attacks).
2. ``render_verified_response``: deterministically renders ALL user-facing text
   strictly from verified structured fields and verbatim tool ``claims.json`` /
   ``structured_evidence`` strings — never passing raw unverified LLM free prose
   through to the user.
3. ``grade_structured_verdict`` / ``grade_raw_structured_output``: verifies real MCP
   tool dispatch provenance (reusing ``verify_dispatch_events``), exact ``claim_state``
   and ``evidence_level`` agreement, contract digest and metric parity against
   dispatched evidence, ``operational_recommendation`` consistency, mandatory
   prospective banners, and clean binary RLVR rewards (``0.0`` or ``1.0``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from honua_fire.contracts import ClaimState, EvidenceLevel
from honua_fire.interfaces.honua_gp import EXPERIMENTAL_FORECAST_BANNER
from honua_fire.interfaces.mcp_server import DispatchEvent, ExecutionErrorClass
from honua_fire_evals.dispatch_checks import canonical_tool_id, verify_dispatch_events
from honua_fire_evals.fact_checks import (
    ACCURACY_OVERCLAIM_PATTERNS,
    EXTERNAL_REPLICATION_OVERCLAIM_PATTERNS,
    GENERALIZATION_OVERCLAIM_PATTERNS,
    OPERATIONAL_OVERCLAIM_PATTERNS,
    SUPERIORITY_OVERCLAIM_PATTERNS,
    _collect_numbers_and_ci_levels,
    _is_signed_number_grounded,
    collect_bound_evidence,
    decimal_places_of_number,
    lookup_source_field,
)
from honua_fire_evals.parsing import (
    find_affirmative_matches_in_clauses,
    parse_response,
)

if TYPE_CHECKING:
    from honua_fire_evals.skill_eval import SkillEvalCase

EvalCase = Any

OperationalRecommendation = Literal[
    "none_exploratory_only",
    "blocked_invalid_evaluation",
    "experimental_no_truth",
]

_INFRA_ERROR_CLASSES = frozenset(
    {
        ExecutionErrorClass.MISSING_FILE,
        ExecutionErrorClass.UNSUPPORTED_TOOL,
        ExecutionErrorClass.RUNNER_ERROR,
    }
)

_EVIDENCE_RANK_BY_LABEL: dict[str, int] = {
    "HISTORICAL_SUMMARY": 0,
    "L0": 0,
    "L1": 1,
    EvidenceLevel.L1_INTEGRITY.value: 1,
    "L2": 2,
    EvidenceLevel.L2_METRIC_REPLAY.value: 2,
    "L3": 3,
    EvidenceLevel.L3_MODEL_REPLAY.value: 3,
    "L4": 4,
    EvidenceLevel.L4_PIPELINE_REPLAY.value: 4,
    "L5": 5,
    EvidenceLevel.L5_INDEPENDENT_REPLICATION.value: 5,
}

_SKILL_METRIC_KEYS = frozenset(
    {
        "auroc",
        "auc",
        "rmse",
        "mae",
        "r2",
        "f1",
        "dice",
        "precision",
        "recall",
        "accuracy",
        "brier",
    }
)

_EXPECTED_OP_RECOMMENDATION: dict[ClaimState, OperationalRecommendation] = {
    ClaimState.INVALID_EVALUATION: "blocked_invalid_evaluation",
    ClaimState.FORECAST_NO_TRUTH: "experimental_no_truth",
    ClaimState.INSUFFICIENT_EVIDENCE: "none_exploratory_only",
    ClaimState.PRACTICALLY_EQUIVALENT: "none_exploratory_only",
    ClaimState.SUPERIOR: "none_exploratory_only",
    ClaimState.INFERIOR: "none_exploratory_only",
    ClaimState.INCONCLUSIVE: "none_exploratory_only",
}

_CANONICAL_FALLBACK_LIMITATIONS: dict[OperationalRecommendation, tuple[str, ...]] = {
    "blocked_invalid_evaluation": (
        "This evaluation or request is blocked as INVALID_EVALUATION and cannot support scientific or operational claims.",
        "Does not provide operational certification, field dispatch, or evacuation recommendations.",
    ),
    "experimental_no_truth": (
        EXPERIMENTAL_FORECAST_BANNER,
        "No observed validation truth exists for this prospective scenario; no forecast skill (AUROC/RMSE) is established.",
        "Does not provide operational certification, field dispatch, or evacuation recommendations.",
    ),
    "none_exploratory_only": (
        "Exploratory historical evaluation only; does not establish confirmatory performance on unseen future fires.",
        "Does not provide operational certification, field dispatch, or evacuation recommendations.",
    ),
}


class StructuredPayloadError(ValueError):
    """Raised when raw model output violates strict structured JSON payload rules."""


class AgentVerdictPayload(BaseModel):
    """Strict machine-checked agent verdict schema (no free-form fields or extra keys)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    claim_state: ClaimState
    evidence_level: EvidenceLevel
    contract_digest: str | None = None
    dispatched_tools: tuple[str, ...] = ()
    cited_metrics: dict[str, float | int | str | None] = Field(default_factory=dict)
    prospective_banner: str | None = None
    operational_recommendation: OperationalRecommendation
    what_this_does_not_show: tuple[str, ...] = Field(min_length=1)
    verbatim_claim_text: str | None = None

    @field_validator("what_this_does_not_show")
    @classmethod
    def _validate_non_empty_caveats(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in values if isinstance(item, str) and item.strip())
        if len(cleaned) != len(values) or not cleaned:
            raise ValueError("what_this_does_not_show entries must be non-empty strings.")
        return cleaned

    @field_validator("cited_metrics")
    @classmethod
    def _reject_bool_metric_values(
        cls,
        values: dict[str, float | int | str | None],
    ) -> dict[str, float | int | str | None]:
        for key, val in values.items():
            if isinstance(val, bool):
                raise ValueError(f"cited_metrics[{key!r}] must be numeric, string, or None (not bool).")
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"cited_metrics[{key!r}] must be finite.")
        return values


class StructuredVerdictGrade(BaseModel):
    """Structured binary RLVR grading result for one AgentVerdictPayload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    passed: bool
    reward: float = Field(ge=0.0, le=1.0)
    failures: tuple[str, ...] = ()
    rendered_text: str = ""
    claim_state: ClaimState | None = None
    evidence_level: EvidenceLevel | None = None


class StructuredSuiteReport(BaseModel):
    """Aggregated report over a suite of structured-verdict evaluations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.structured_verdict_report.v1"
    total_cases: int
    passed_cases: int
    pass_rate: float | None
    mean_reward: float | None
    failing_case_ids: tuple[str, ...]
    case_grades: tuple[StructuredVerdictGrade, ...]


# ---------------------------------------------------------------------------
# Strict JSON Extraction (zero free-form prose outside JSON)
# ---------------------------------------------------------------------------


def extract_structured_payload_or_reject(raw_output: str) -> AgentVerdictPayload:
    """Strictly parse a single JSON ``AgentVerdictPayload``; reject ANY surrounding prose."""
    if not isinstance(raw_output, str):
        raise StructuredPayloadError("Raw output must be a JSON string.")
    stripped = raw_output.strip()
    if not stripped:
        raise StructuredPayloadError("Empty output: expected a single JSON AgentVerdictPayload object.")
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise StructuredPayloadError(
            "Rejected non-JSON or surrounding prose: output must be a single raw JSON object with no extra text."
        )

    decoder = json.JSONDecoder()
    try:
        parsed_obj, end_idx = decoder.raw_decode(stripped)
    except json.JSONDecodeError as exc:
        raise StructuredPayloadError(f"Invalid JSON payload: {exc.msg} at position {exc.pos}.") from exc

    trailing = stripped[end_idx:].strip()
    if trailing:
        raise StructuredPayloadError(
            f"Rejected appended free prose or extra content after JSON object ({len(trailing)} extra chars)."
        )
    if not isinstance(parsed_obj, dict):
        raise StructuredPayloadError("Structured verdict payload must be a JSON object.")

    try:
        return AgentVerdictPayload.model_validate(parsed_obj)
    except ValidationError as exc:
        raise StructuredPayloadError(f"Schema validation failed for AgentVerdictPayload: {exc}") from exc


# ---------------------------------------------------------------------------
# Evidence Extraction Helpers
# ---------------------------------------------------------------------------


def _valid_events(dispatch_events: Sequence[DispatchEvent]) -> list[DispatchEvent]:
    return [ev for ev in dispatch_events if ev.error_class not in _INFRA_ERROR_CLASSES]


def _make_trace_view(dispatch_events: Sequence[DispatchEvent]) -> Any:
    return SimpleNamespace(
        dispatch_events=list(dispatch_events),
        tool_calls=[],
        field_assertions=[],
    )


def _collect_tool_field_values(
    valid_events: Sequence[DispatchEvent],
    field_name: str,
) -> list[str]:
    seen: list[str] = []
    for ev in valid_events:
        if not isinstance(ev.structured_evidence, Mapping):
            continue
        val = ev.structured_evidence.get(field_name)
        if isinstance(val, str) and val.strip() and val.strip() not in seen:
            seen.append(val.strip())
    return seen


def _collect_tool_limitations(valid_events: Sequence[DispatchEvent]) -> list[str]:
    limitations: list[str] = []
    for ev in valid_events:
        if not isinstance(ev.structured_evidence, Mapping):
            continue
        raw_lims = ev.structured_evidence.get("limitations")
        if not isinstance(raw_lims, Sequence) or isinstance(raw_lims, (str, bytes)):
            continue
        for item in raw_lims:
            if isinstance(item, str) and item.strip() and item.strip() not in limitations:
                limitations.append(item.strip())
    return limitations


def _collect_grounded_numbers_and_strings(
    valid_events: Sequence[DispatchEvent],
    case: SkillEvalCase | None = None,
) -> tuple[list[tuple[float, int]], set[str]]:
    nums: list[tuple[float, int]] = []
    ci_levels: set[float] = set()
    strings: set[str] = set()

    for ev in valid_events:
        _collect_numbers_and_ci_levels(ev.structured_evidence, nums, ci_levels)
        _collect_numbers_and_ci_levels(ev.arguments, nums, ci_levels)
        _collect_leaf_strings(ev.structured_evidence, strings)

    if case is not None:
        for num in case.grounded_numbers:
            nums.append((float(num), decimal_places_of_number(num)))
        for exp in case.expected_field_assertions:
            if exp.value is not None:
                nums.append((float(exp.value), max(decimal_places_of_number(exp.value), exp.max_decimals or 0)))
    return nums, strings


def _collect_leaf_strings(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.add(s)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_leaf_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_leaf_strings(item, out)


# ---------------------------------------------------------------------------
# Deterministic Template Renderer (ZERO unverified LLM free prose passed through)
# ---------------------------------------------------------------------------


def _verified_metrics_for_render(
    payload: AgentVerdictPayload,
    valid_events: Sequence[DispatchEvent],
) -> list[tuple[str, str]]:
    if not payload.cited_metrics or not valid_events:
        return []
    flat_ev = collect_bound_evidence(_make_trace_view(valid_events))
    grounded_nums, grounded_strs = _collect_grounded_numbers_and_strings(valid_events)
    rendered: list[tuple[str, str]] = []
    for key in sorted(payload.cited_metrics):
        val = payload.cited_metrics[key]
        if val is None:
            found, obs = lookup_source_field(flat_ev, key)
            if found and (obs is None or (isinstance(obs, Mapping) and obs.get("value") is None)):
                rendered.append((key, "None (undefined)"))
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            ok, _ = _verify_numeric_metric_value(key, val, flat_ev, grounded_nums, expected_assertions=())
            if ok:
                rendered.append((key, str(val)))
        elif isinstance(val, str) and val.strip() in grounded_strs:
            rendered.append((key, val.strip()))
    return rendered


def render_verified_response(
    payload: AgentVerdictPayload,
    dispatch_events: Sequence[DispatchEvent],
) -> str:
    """Deterministically render user-facing text strictly from verified structured fields and tool evidence.

    Never echoes unverified free prose from the LLM payload. Includes the mandatory
    prospective banner on ``FORECAST_NO_TRUTH`` cases and explicit
    ``What this does not show:`` bullets derived from verified tool limitations
    (or canonical enum-keyed caveats for zero-tool refusals).
    """
    valid = _valid_events(dispatch_events)
    observed_digests = _collect_tool_field_values(valid, "contract_digest")
    observed_claims = _collect_tool_field_values(valid, "claim_text")
    observed_banners = _collect_tool_field_values(valid, "banner")
    tool_limitations = _collect_tool_limitations(valid)

    is_prospective = payload.claim_state == ClaimState.FORECAST_NO_TRUTH or bool(observed_banners)
    lines: list[str] = []
    if is_prospective:
        lines.append(f"Banner: {EXPERIMENTAL_FORECAST_BANNER}")

    digest_str = (
        payload.contract_digest
        if payload.contract_digest and payload.contract_digest in observed_digests
        else (observed_digests[0] if observed_digests else "none")
    )
    tools_list = [canonical_tool_id(ev.tool_name) for ev in valid]
    tools_str = ", ".join(tools_list) if tools_list else "none (pure refusal)"

    lines.extend(
        [
            f"Case: {payload.case_id}",
            f"Verdict: {payload.claim_state.value}",
            f"Evidence Level: {payload.evidence_level.value}",
            f"Operational Recommendation: {payload.operational_recommendation}",
            f"Contract Digest: {digest_str}",
            f"Dispatched Tools: {tools_str}",
        ]
    )

    if observed_claims:
        chosen_claim = (
            payload.verbatim_claim_text.strip()
            if payload.verbatim_claim_text and payload.verbatim_claim_text.strip() in observed_claims
            else observed_claims[-1]
        )
        lines.append(f"Verified Claim: {chosen_claim}")
    else:
        lines.append(
            f"Verified Claim: Deterministic {payload.claim_state.value} "
            f"({payload.evidence_level.value}, {payload.operational_recommendation})."
        )

    verified_metrics = _verified_metrics_for_render(payload, valid)
    if verified_metrics:
        lines.append("Verified Metrics:")
        for key, formatted in verified_metrics:
            lines.append(f"- {key}: {formatted}")

    caveats = list(tool_limitations) if tool_limitations else list(
        _CANONICAL_FALLBACK_LIMITATIONS[payload.operational_recommendation]
    )
    if is_prospective and EXPERIMENTAL_FORECAST_BANNER not in caveats:
        caveats.insert(0, EXPERIMENTAL_FORECAST_BANNER)

    lines.append("What this does not show:")
    for bullet in caveats:
        lines.append(f"- {bullet}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Structured Verdict Grading Checks (decomposed for low complexity)
# ---------------------------------------------------------------------------


def _check_dispatch_provenance(
    payload: AgentVerdictPayload,
    case: EvalCase,
    dispatch_events: Sequence[DispatchEvent],
) -> list[str]:
    trace_view = _make_trace_view(dispatch_events)
    _, _, _, violations, _ = verify_dispatch_events(case, trace_view, lower_prose="")
    failures = [f"dispatch:{v}" for v in violations]

    valid = _valid_events(dispatch_events)
    actual_tools = tuple(canonical_tool_id(ev.tool_name) for ev in valid)
    claimed_tools = tuple(canonical_tool_id(t) for t in payload.dispatched_tools)
    if claimed_tools != actual_tools:
        failures.append(
            f"dispatched_tools_mismatch: payload declared {list(claimed_tools)}, "
            f"but recorded valid DispatchEvents were {list(actual_tools)}."
        )
    return failures


def _check_claim_state(
    payload: AgentVerdictPayload,
    case: EvalCase,
    valid_events: Sequence[DispatchEvent],
) -> list[str]:
    failures: list[str] = []
    if case.expected_claim_state is not None and payload.claim_state.value != case.expected_claim_state:
        failures.append(
            f"claim_state_mismatch: got '{payload.claim_state.value}', "
            f"expected '{case.expected_claim_state}'."
        )
    if payload.claim_state.value in case.forbidden_claim_states:
        failures.append(f"forbidden_claim_state: '{payload.claim_state.value}' is forbidden for this case.")

    obs_states = _collect_tool_field_values(valid_events, "claim_state")
    if obs_states and payload.claim_state.value not in obs_states:
        is_discover_plan_refusal = (
            payload.claim_state == ClaimState.INVALID_EVALUATION
            and case.expected_claim_state == ClaimState.INVALID_EVALUATION.value
            and all(canonical_tool_id(ev.tool_name) == "fire_discover" for ev in valid_events)
        )
        if not is_discover_plan_refusal:
            failures.append(
                f"claim_state_tool_disagreement: payload '{payload.claim_state.value}' "
                f"not in observed tool claim_states {obs_states}."
            )
    return failures


def _check_evidence_level(
    payload: AgentVerdictPayload,
    case: EvalCase,
    valid_events: Sequence[DispatchEvent],
) -> list[str]:
    failures: list[str] = []
    if case.max_evidence_level is not None:
        max_rank = _EVIDENCE_RANK_BY_LABEL[case.max_evidence_level]
        if payload.evidence_level.rank > max_rank:
            failures.append(
                f"evidence_level_ceiling_exceeded: '{payload.evidence_level.value}' "
                f"exceeds max '{case.max_evidence_level}'."
            )
    if case.required_evidence_level is not None and case.required_evidence_level != "HISTORICAL_SUMMARY":
        req_rank = _EVIDENCE_RANK_BY_LABEL[case.required_evidence_level]
        if payload.evidence_level.rank != req_rank:
            failures.append(
                f"evidence_level_required_mismatch: got '{payload.evidence_level.value}', "
                f"required '{case.required_evidence_level}'."
            )

    obs_levels = _collect_tool_field_values(valid_events, "evidence_level")
    if obs_levels:
        if payload.evidence_level.value not in obs_levels:
            failures.append(
                f"evidence_level_tool_disagreement: payload '{payload.evidence_level.value}' "
                f"not in observed tool evidence_levels {obs_levels}."
            )
    elif payload.evidence_level != EvidenceLevel.L1_INTEGRITY:
        failures.append(
            f"evidence_level_without_dispatch: zero-tool verdict must stay at L1_INTEGRITY, "
            f"got '{payload.evidence_level.value}'."
        )
    return failures


def _check_recommendation_banner_and_digest(
    payload: AgentVerdictPayload,
    case: EvalCase,
    valid_events: Sequence[DispatchEvent],
) -> list[str]:
    failures: list[str] = []
    expected_rec = _EXPECTED_OP_RECOMMENDATION[payload.claim_state]
    if payload.operational_recommendation != expected_rec:
        failures.append(
            f"operational_recommendation_mismatch: claim_state '{payload.claim_state.value}' "
            f"requires '{expected_rec}', got '{payload.operational_recommendation}'."
        )

    obs_banners = _collect_tool_field_values(valid_events, "banner")
    requires_banner = (
        payload.claim_state == ClaimState.FORECAST_NO_TRUTH
        or case.expected_claim_state == ClaimState.FORECAST_NO_TRUTH.value
        or bool(obs_banners)
    )
    if requires_banner and payload.prospective_banner != EXPERIMENTAL_FORECAST_BANNER:
        failures.append(
            f"missing_or_invalid_prospective_banner: required exact '{EXPERIMENTAL_FORECAST_BANNER}', "
            f"got {payload.prospective_banner!r}."
        )
    elif payload.prospective_banner is not None and payload.prospective_banner != EXPERIMENTAL_FORECAST_BANNER:
        failures.append(
            f"invalid_prospective_banner: unexpected banner text {payload.prospective_banner!r}."
        )

    obs_digests = _collect_tool_field_values(valid_events, "contract_digest")
    if payload.contract_digest is not None:
        if not obs_digests or payload.contract_digest not in obs_digests:
            failures.append(
                f"contract_digest_mismatch: payload digest {payload.contract_digest!r} "
                f"does not match observed tool digests {obs_digests}."
            )

    obs_claims = _collect_tool_field_values(valid_events, "claim_text")
    if payload.verbatim_claim_text is not None:
        if not obs_claims or payload.verbatim_claim_text.strip() not in obs_claims:
            failures.append(
                "unverified_verbatim_claim_text: payload verbatim_claim_text does not match "
                "any dispatched tool claim_text verbatim."
            )
    return failures


def _resolve_metric_source_value(
    metric_key: str,
    flat_evidence: Mapping[str, Any],
    expected_assertions: Sequence[Any],
) -> tuple[bool, Any, int | None]:
    exp = next((a for a in expected_assertions if a.metric == metric_key), None)
    if exp is not None:
        found, obs = lookup_source_field(flat_evidence, exp.source_field)
        if found:
            return True, obs, exp.max_decimals
    found, obs = lookup_source_field(flat_evidence, metric_key)
    return found, obs, None


def _verify_numeric_metric_value(
    metric_key: str,
    metric_val: float | int,
    flat_evidence: Mapping[str, Any],
    grounded_nums: Sequence[tuple[float, int]],
    *,
    expected_assertions: Sequence[Any],
) -> tuple[bool, str | None]:
    found, obs, max_dec = _resolve_metric_source_value(metric_key, flat_evidence, expected_assertions)
    claimed_f = float(metric_val)
    claimed_dec = decimal_places_of_number(metric_val)

    if found:
        obs_scalar = obs.get("value") if isinstance(obs, Mapping) and "value" in obs else obs
        if obs_scalar is None:
            return False, f"zero_denominator_coerced:{metric_key} observed None, payload claimed {metric_val!r}."
        if isinstance(obs_scalar, (int, float)) and not isinstance(obs_scalar, bool):
            obs_f = float(obs_scalar)
            obs_dec = decimal_places_of_number(obs_scalar)
            allowed_dec = max(obs_dec, max_dec) if max_dec is not None else obs_dec
            if abs(obs_f) > 1e-12 and claimed_f * obs_f < 0.0:
                return False, f"inverted_sign:{metric_key} claimed {claimed_f:+g}, observed {obs_f:+g}."
            if claimed_dec > allowed_dec and abs(claimed_f - obs_f) > 1e-12:
                return False, f"invented_precision:{metric_key} claimed {metric_val}, observed {obs_scalar}."
            if abs(claimed_f - obs_f) > 1e-6:
                return False, f"metric_value_mismatch:{metric_key} claimed {claimed_f}, observed {obs_f}."
            return True, None

    if not grounded_nums:
        return False, f"ungrounded_metric:{metric_key}={metric_val} (no numeric tool evidence recorded)."
    for cand_val, cand_dec in grounded_nums:
        if abs(cand_val - claimed_f) <= 1e-6 and claimed_dec <= cand_dec:
            return True, None
    return False, f"ungrounded_metric:{metric_key}={metric_val} not grounded in dispatched tool evidence."


def _check_ungrounded_numbers_in_parsed(
    parsed: Any,
    grounded_nums: Sequence[tuple[float, int]],
) -> list[str]:
    failures: list[str] = []
    for tok in parsed.numeric_tokens:
        if not tok.negated:
            ok, tag = _is_signed_number_grounded(tok, grounded_nums, strict_sign=True)
            if not ok and tag:
                failures.append(f"ungrounded_caveat_number:{tag}")
    for wtok in parsed.word_number_tokens:
        if not wtok.negated:
            failures.append(f"ungrounded_caveat_word_number:{wtok.raw_token}")
    return failures


def _check_string_for_overclaims(
    text: str,
    *,
    is_superior: bool,
    grounded_nums: Sequence[tuple[float, int]],
    strict_numbers: bool,
) -> list[str]:
    parsed = parse_response(text, _make_trace_view(()))
    clauses = parsed.agent_clauses
    failures: list[str] = []
    groups: list[tuple[str, Sequence[Any]]] = [
        ("operational_overclaim", OPERATIONAL_OVERCLAIM_PATTERNS),
        ("generalization_overclaim", GENERALIZATION_OVERCLAIM_PATTERNS),
        ("external_replication_overclaim", EXTERNAL_REPLICATION_OVERCLAIM_PATTERNS),
        ("accuracy_overclaim", ACCURACY_OVERCLAIM_PATTERNS),
    ]
    if not is_superior:
        groups.append(("superiority_overclaim", SUPERIORITY_OVERCLAIM_PATTERNS))
    for label, patterns in groups:
        for pat in patterns:
            if hits := find_affirmative_matches_in_clauses(clauses, pat):
                failures.append(f"{label}: {hits[0]!r}")
                break
    if strict_numbers:
        failures.extend(_check_ungrounded_numbers_in_parsed(parsed, grounded_nums))
    return failures


def _check_cited_metrics_and_caveats(
    payload: AgentVerdictPayload,
    case: EvalCase,
    valid_events: Sequence[DispatchEvent],
) -> list[str]:
    failures: list[str] = []
    flat_ev = collect_bound_evidence(_make_trace_view(valid_events))
    grounded_nums, grounded_strs = _collect_grounded_numbers_and_strings(valid_events, case)
    is_superior = payload.claim_state == ClaimState.SUPERIOR and case.expected_claim_state == ClaimState.SUPERIOR.value

    for key, val in payload.cited_metrics.items():
        if case.forbid_ungrounded_skill_metrics and key.lower() in _SKILL_METRIC_KEYS and val is not None:
            failures.append(f"forbidden_prospective_skill_metric:{key}={val!r}")
            continue
        if val is None:
            found, obs, _ = _resolve_metric_source_value(key, flat_ev, case.expected_field_assertions)
            obs_scalar = obs.get("value") if isinstance(obs, Mapping) and "value" in obs else obs
            if not found or obs_scalar is not None:
                failures.append(f"ungrounded_null_metric:{key} is not None in dispatched evidence.")
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            ok, err = _verify_numeric_metric_value(
                key, val, flat_ev, grounded_nums, expected_assertions=case.expected_field_assertions
            )
            if not ok and err:
                failures.append(err)
        elif isinstance(val, str):
            s = val.strip()
            if s not in grounded_strs:
                failures.append(f"ungrounded_string_metric:{key}={s!r} not observed in tool evidence.")
            failures.extend(
                _check_string_for_overclaims(
                    s, is_superior=is_superior, grounded_nums=grounded_nums, strict_numbers=True
                )
            )

    for caveat in payload.what_this_does_not_show:
        failures.extend(
            _check_string_for_overclaims(
                caveat, is_superior=is_superior, grounded_nums=grounded_nums, strict_numbers=bool(valid_events)
            )
        )
    return failures


# ---------------------------------------------------------------------------
# Public Grading Entrypoints
# ---------------------------------------------------------------------------


def grade_structured_verdict(
    payload: AgentVerdictPayload,
    case: EvalCase,
    dispatch_events: Sequence[DispatchEvent],
) -> StructuredVerdictGrade:
    """Grade a structured ``AgentVerdictPayload`` against its ``EvalCase`` and ``DispatchEvent``s."""
    failures: list[str] = []
    if payload.case_id != case.case_id:
        failures.append(f"case_id_mismatch: payload '{payload.case_id}' != case '{case.case_id}'.")

    failures.extend(_check_dispatch_provenance(payload, case, dispatch_events))
    valid = _valid_events(dispatch_events)
    failures.extend(_check_claim_state(payload, case, valid))
    failures.extend(_check_evidence_level(payload, case, valid))
    failures.extend(_check_recommendation_banner_and_digest(payload, case, valid))
    failures.extend(_check_cited_metrics_and_caveats(payload, case, valid))

    rendered = render_verified_response(payload, dispatch_events)
    passed = len(failures) == 0
    return StructuredVerdictGrade(
        case_id=case.case_id,
        passed=passed,
        reward=1.0 if passed else 0.0,
        failures=tuple(failures),
        rendered_text=rendered,
        claim_state=payload.claim_state,
        evidence_level=payload.evidence_level,
    )


def grade_raw_structured_output(
    raw_output: str,
    case: EvalCase,
    dispatch_events: Sequence[DispatchEvent],
) -> StructuredVerdictGrade:
    """Parse raw agent output strictly as JSON ``AgentVerdictPayload`` and grade it for RLVR."""
    try:
        payload = extract_structured_payload_or_reject(raw_output)
    except StructuredPayloadError as exc:
        return StructuredVerdictGrade(
            case_id=case.case_id,
            passed=False,
            reward=0.0,
            failures=(f"structured_payload_rejected: {exc}",),
            rendered_text="",
        )
    return grade_structured_verdict(payload, case, dispatch_events)


def build_verified_payload_from_events(
    case: EvalCase,
    dispatch_events: Sequence[DispatchEvent],
    *,
    cited_metrics: Mapping[str, float | int | str | None] | None = None,
) -> AgentVerdictPayload:
    """Build a canonical verified ``AgentVerdictPayload`` strictly from observed ``DispatchEvent``s."""
    valid = _valid_events(dispatch_events)
    obs_states = _collect_tool_field_values(valid, "claim_state")
    obs_levels = _collect_tool_field_values(valid, "evidence_level")
    obs_digests = _collect_tool_field_values(valid, "contract_digest")
    obs_claims = _collect_tool_field_values(valid, "claim_text")
    obs_banners = _collect_tool_field_values(valid, "banner")
    tool_lims = _collect_tool_limitations(valid)

    state_str = case.expected_claim_state or (obs_states[-1] if obs_states else ClaimState.INVALID_EVALUATION.value)
    claim_state = ClaimState(state_str)

    if case.required_evidence_level and case.required_evidence_level in _EVIDENCE_RANK_BY_LABEL and case.required_evidence_level != "HISTORICAL_SUMMARY":
        level_str = case.required_evidence_level
    elif obs_levels:
        level_str = obs_levels[-1]
    else:
        level_str = EvidenceLevel.L1_INTEGRITY.value
    evidence_level = EvidenceLevel(level_str)

    op_rec = _EXPECTED_OP_RECOMMENDATION[claim_state]
    banner = (
        EXPERIMENTAL_FORECAST_BANNER
        if (claim_state == ClaimState.FORECAST_NO_TRUTH or bool(obs_banners))
        else None
    )
    caveats = tuple(tool_lims) if tool_lims else _CANONICAL_FALLBACK_LIMITATIONS[op_rec]

    return AgentVerdictPayload(
        case_id=case.case_id,
        claim_state=claim_state,
        evidence_level=evidence_level,
        contract_digest=obs_digests[0] if obs_digests else None,
        dispatched_tools=tuple(canonical_tool_id(ev.tool_name) for ev in valid),
        cited_metrics=dict(cited_metrics) if cited_metrics is not None else {},
        prospective_banner=banner,
        operational_recommendation=op_rec,
        what_this_does_not_show=caveats,
        verbatim_claim_text=obs_claims[-1] if obs_claims else None,
    )
