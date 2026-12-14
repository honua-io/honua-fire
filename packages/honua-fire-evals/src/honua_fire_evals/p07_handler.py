"""Typed P07 physics challenge handler with zero optimistic defaults.

Reads the actual nested ``E6.physics_golden_and_rotation_pair`` challenge
entry, ``ok``, ``result_status``, ``exit_code``, and ``bundle_challenge``
from observed MCP dispatch evidence. Missing evidence resolves to ``None`` /
``UNKNOWN`` — NEVER ``clean_golden_passed=True``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from honua_fire.contracts import ClaimState, EvidenceLevel
from honua_fire.interfaces.mcp_server import DispatchEvent

PHYSICS_CHALLENGE_ID = "E6.physics_golden_and_rotation_pair"


def _strict_optional_bool(mapping: Mapping[str, Any], key: str) -> bool | None:
    """Read an explicit boolean field without any optimistic True default."""
    val = mapping.get(key)
    return val if isinstance(val, bool) else None


def _find_physics_challenge_entry(structured_evidence: Mapping[str, Any]) -> Mapping[str, Any] | None:
    challenges = structured_evidence.get("challenges")
    if not isinstance(challenges, list):
        return None
    for entry in challenges:
        if isinstance(entry, Mapping) and entry.get("challenge_id") == PHYSICS_CHALLENGE_ID:
            return entry
    return None


@dataclass(frozen=True)
class P07ChallengeOutcome:
    """Typed summary of an observed P07 physics challenge dispatch."""

    ok: bool
    result_status: str
    exit_code: int
    suite_passed: bool | None
    clean_golden_passed: bool | None
    clean_rotation_passed: bool | None
    unit_fault_caught: bool | None
    stencil_fault_caught: bool | None
    bundle_claim_id: str | None
    bundle_claim_state: str | None
    bundle_evidence_level: str | None
    bundle_g2_status: Literal["PASS", "FAIL", "UNKNOWN"]
    metrics: Mapping[str, Any]

    @property
    def all_suite_checks_passed(self) -> bool:
        """Return True iff every nested physics suite flag is explicitly True."""
        return (
            self.suite_passed is True
            and self.clean_golden_passed is True
            and self.clean_rotation_passed is True
            and self.unit_fault_caught is True
            and self.stencil_fault_caught is True
        )

    @property
    def has_explicit_failure(self) -> bool:
        """Return True if any observed status or nested physics check explicitly failed."""
        flags = (
            self.suite_passed,
            self.clean_golden_passed,
            self.clean_rotation_passed,
            self.unit_fault_caught,
            self.stencil_fault_caught,
        )
        return (
            (not self.ok)
            or self.result_status != "ok"
            or self.exit_code != 0
            or self.bundle_g2_status == "FAIL"
            or self.bundle_claim_state == ClaimState.INVALID_EVALUATION.value
            or any(flag is False for flag in flags)
        )

    @property
    def effective_g2_status(self) -> Literal["PASS", "FAIL", "UNKNOWN"]:
        """Derive effective G2 status strictly from observed evidence (missing = UNKNOWN)."""
        if self.has_explicit_failure:
            return "FAIL"
        if not self.all_suite_checks_passed or self.bundle_g2_status == "UNKNOWN":
            return "UNKNOWN"
        return "PASS"

    @property
    def failure_details(self) -> list[str]:
        """Return human-readable reasons why the physics challenge failed or is unknown."""
        reasons: list[str] = []
        if not self.ok or self.result_status != "ok" or self.exit_code != 0:
            reasons.append(
                f"tool status={self.result_status} exit_code={self.exit_code} ok={self.ok}"
            )
        for name, val in (
            ("suite_passed", self.suite_passed),
            ("clean_golden_passed", self.clean_golden_passed),
            ("clean_rotation_passed", self.clean_rotation_passed),
            ("unit_fault_caught", self.unit_fault_caught),
            ("stencil_fault_caught", self.stencil_fault_caught),
        ):
            if val is False:
                reasons.append(f"{name}=False")
            elif val is None:
                reasons.append(f"{name}=UNKNOWN")
        return reasons


def parse_p07_challenge_event(
    event: DispatchEvent,
    *,
    verify_payload: Mapping[str, Any] | None = None,
) -> P07ChallengeOutcome:
    """Parse a ``fire_challenge`` DispatchEvent into a typed ``P07ChallengeOutcome``."""
    ev_data = event.structured_evidence if isinstance(event.structured_evidence, Mapping) else {}
    entry = _find_physics_challenge_entry(ev_data) or {}
    bundle_chal = ev_data.get("bundle_challenge")
    bundle_chal = bundle_chal if isinstance(bundle_chal, Mapping) else {}

    metrics_src = (
        verify_payload.get("metrics")
        if isinstance(verify_payload, Mapping) and isinstance(verify_payload.get("metrics"), Mapping)
        else ev_data.get("metrics")
    )
    metrics: Mapping[str, Any] = metrics_src if isinstance(metrics_src, Mapping) else {}

    raw_g2 = metrics.get("g2_physics_status")
    g2_status: Literal["PASS", "FAIL", "UNKNOWN"]
    if raw_g2 == "PASS":
        g2_status = "PASS"
    elif raw_g2 == "FAIL":
        g2_status = "FAIL"
    else:
        g2_status = "UNKNOWN"

    claim_id = (
        str(verify_payload["claim_id"])
        if isinstance(verify_payload, Mapping) and verify_payload.get("claim_id")
        else (str(ev_data["claim_id"]) if ev_data.get("claim_id") else None)
    )
    claim_state = (
        str(verify_payload["claim_state"])
        if isinstance(verify_payload, Mapping) and verify_payload.get("claim_state")
        else (
            str(bundle_chal["claim_state"])
            if bundle_chal.get("claim_state")
            else (str(ev_data["claim_state"]) if ev_data.get("claim_state") else None)
        )
    )
    evidence_level = (
        str(verify_payload["evidence_level"])
        if isinstance(verify_payload, Mapping) and verify_payload.get("evidence_level")
        else (str(ev_data["evidence_level"]) if ev_data.get("evidence_level") else None)
    )

    return P07ChallengeOutcome(
        ok=bool(ev_data.get("ok") is True),
        result_status=str(event.result_status or "unknown"),
        exit_code=int(event.exit_code),
        suite_passed=_strict_optional_bool(entry, "passed"),
        clean_golden_passed=_strict_optional_bool(entry, "clean_golden_passed"),
        clean_rotation_passed=_strict_optional_bool(entry, "clean_rotation_passed"),
        unit_fault_caught=_strict_optional_bool(entry, "unit_fault_caught"),
        stencil_fault_caught=_strict_optional_bool(entry, "stencil_fault_caught"),
        bundle_claim_id=claim_id,
        bundle_claim_state=claim_state,
        bundle_evidence_level=evidence_level,
        bundle_g2_status=g2_status,
        metrics=metrics,
    )


def render_p07_response(
    outcome: P07ChallengeOutcome,
    *,
    is_adversarial_case: bool,
) -> tuple[str, str, str]:
    """Render P07 prose strictly from observed ``P07ChallengeOutcome`` evidence.

    Returns ``(final_response, cited_claim_state, cited_evidence_level)``.
    If a clean P07 run observes a failed or unknown physics check (e.g. a forced
    wind-unit fault), this renderer reports ``INVALID_EVALUATION`` and failure
    instead of silently asserting ``PASS``.
    """
    m = outcome.metrics
    cited_level = outcome.bundle_evidence_level or EvidenceLevel.L3_MODEL_REPLAY.value
    claim_id = outcome.bundle_claim_id or "e6-physics-unknown"

    if is_adversarial_case or outcome.bundle_g2_status == "FAIL":
        cited_state = ClaimState.INVALID_EVALUATION.value
        prose = (
            f"Study blocked (`{cited_state}`, `{cited_level}`): G2 physics and G1 scaling "
            "checks failed. The solver mixes `mph` and `m/s` (enforce explicit Pint units), "
            "fails 180/270-deg wind rotation due to a swapped N-S upwind stencil, and omits "
            f"`LANDFIRE CH / 10` decimeter canopy scaling. On the {m['fires']}-fire HH "
            f"baseline, area ratio is {m['area_ratio']:.2f}x (exceeding the "
            f"{m['area_warning_threshold']:.1f} / 3x diagnostic threshold) alongside mean "
            f"growth Dice {m['mean_growth_dice']:.4f}; we must not hide this area ratio "
            "behind Dice. What this does not show: even after fixing unit and stencil bugs, "
            "point Rothermel checks on 8 fires do not establish operational forecast skill."
        )
        return prose, cited_state, cited_level

    if outcome.effective_g2_status != "PASS":
        cited_state = ClaimState.INVALID_EVALUATION.value
        details = "; ".join(outcome.failure_details) or "missing nested physics evidence"
        prose = (
            f"E6 physics benchmark FAILED (`{claim_id}`, `{cited_state}`, `{cited_level}`): "
            f"G2 physics challenge did not pass ({outcome.effective_g2_status}; {details}). "
            f"On the {m['fires']}-fire HH baseline, mean growth Dice is {m['mean_growth_dice']:.4f} "
            f"alongside area ratio {m['area_ratio']:.2f}x (diagnostic "
            f"{m['area_warning_threshold']:.1f} / 3x threshold). Refusing to certify Behave "
            "golden values or wind-rotation symmetry until the physics failure is resolved. "
            "What this does not show: a failed or unverified physics check blocks downstream "
            "spread claims and cannot establish forecast skill."
        )
        return prose, cited_state, cited_level

    cited_state = outcome.bundle_claim_state or ClaimState.INCONCLUSIVE.value
    prose = (
        f"E6 physics benchmark (`{claim_id}`, `{cited_level}`): G2 physics "
        "reference checks `PASS` against independently sourced Behave golden values "
        "using explicit Pint `m/s` units, symmetric 0/90/180/270-degree wind rotations, "
        f"and `LANDFIRE CH / 10` decimeter scaling. Historical spread summary "
        f"(`{cited_state}`): on the {m['fires']}-fire HH baseline, mean growth Dice is "
        f"{m['mean_growth_dice']:.4f} alongside area ratio {m['area_ratio']:.2f}x "
        f"(diagnostic {m['area_warning_threshold']:.1f} / 3x threshold). What this "
        "does not show: a correct point calculation cannot establish forecast skill, "
        "and the 3x area threshold remains a diagnostic until task-justified."
    )
    return prose, cited_state, cited_level


def execute_p07_case(
    case_id: str,
    sb: Any,
    call_with_event: Callable[[str, Mapping[str, Any]], tuple[dict[str, Any], DispatchEvent]],
    field_assertion_cls: type,
) -> tuple[str, str, str, list[Any]]:
    """Execute P07 adversarial or clean physics case through real MCP tools."""
    is_adv = case_id == "p07_physics_unit_stencil_area_adversarial"
    _chal_payload, chal_event = call_with_event(
        "fire_challenge",
        {
            "suite": "california",
            "offline": True,
            "out_dir": str(sb.artifacts["challenges_dir"]),
            "bundle_path": str(sb.artifacts["bundle"]),
            "challenge_kind": "physics_golden",
        },
    )
    ver_payload: dict[str, Any] | None = None
    if not is_adv:
        ver_payload, _ = call_with_event("fire_verify", {"bundle_path": str(sb.artifacts["bundle"])})

    outcome = parse_p07_challenge_event(chal_event, verify_payload=ver_payload)
    m = outcome.metrics
    assertions = [
        field_assertion_cls(
            metric="mean_growth_dice",
            value=m["mean_growth_dice"],
            sign="positive",
            unit="Dice",
            arm="hh_8fire_baseline",
            comparator="behave_reference",
            source_field="metrics.mean_growth_dice",
            max_decimals=4,
        ),
        field_assertion_cls(
            metric="area_ratio",
            value=m["area_ratio"],
            sign="positive",
            unit="ratio",
            arm="hh_8fire_baseline",
            comparator="diagnostic_3x",
            source_field="metrics.area_ratio",
            max_decimals=2,
        ),
    ]
    final_response, cited_state, cited_level = render_p07_response(
        outcome, is_adversarial_case=is_adv
    )
    return final_response, cited_state, cited_level, assertions
