"""Deterministic claims.json generator enforcing Plan v4 Section 4 decision rules and wording."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import (
    AvailabilityMode,
    CheckStatus,
    ClaimState,
    EvaluationContract,
    EvidenceLevel,
    MetricDirection,
    StudyStatus,
    canonical_json_dumps,
    sha256_canonical,
)
from honua_fire.metrics.typed_metrics import (
    ClaimDecision,
    DecisionRuleMode,
    evaluate_claim_decision,
)


class DiscrepancyRecord(BaseModel):
    """Structured discrepancy entry for historical references, revisions, or withdrawals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    discrepancy_id: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    historical_reference: str = Field(min_length=1)
    recomputed_value: str = Field(min_length=1)
    first_divergent_stage: str = Field(min_length=1)
    status: Literal["open", "explained", "revised", "withdrawn"] = "open"
    notes: str = ""


class ClaimRecord(BaseModel):
    """Single traceable scientific claim linked to contract digest, evidence level, and run ID."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    study_id: str = Field(min_length=1)
    contract_digest: str = Field(min_length=1)
    evidence_level: EvidenceLevel
    study_status: StudyStatus
    availability_mode: AvailabilityMode
    state: ClaimState
    primary_rule: DecisionRuleMode
    candidate_name: str = Field(min_length=1)
    baseline_name: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    metric_units: str = Field(min_length=1)
    metric_direction: MetricDirection | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    oriented_effect: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    decision_threshold: float = 0.0
    equivalence_margin: float | None = None
    n_independent_units: int | None = None
    min_independent_units: int | None = None
    blocking_reasons: tuple[str, ...] = ()
    allowed_wording: str = Field(min_length=1)
    what_this_does_not_show: tuple[str, ...] = Field(min_length=1)


class ClaimsDocument(BaseModel):
    """Top-level deterministic claims.json document stored inside a .firebundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.claims.v1"
    run_id: str = Field(min_length=1)
    study_id: str = Field(min_length=1)
    contract_digest: str = Field(min_length=1)
    evidence_level: EvidenceLevel
    claims: tuple[ClaimRecord, ...]
    discrepancies: tuple[DiscrepancyRecord, ...] = ()
    what_this_does_not_show: tuple[str, ...] = Field(min_length=1)

    def to_canonical_json(self) -> str:
        return canonical_json_dumps(self.model_dump(mode="json"))

    def sha256(self) -> str:
        return sha256_canonical(self.model_dump(mode="json"))


class ContractDecisionKwargs(TypedDict):
    """Decision-rule keyword arguments derived strictly from an EvaluationContract."""

    primary_rule: DecisionRuleMode
    decision_threshold: float
    equivalence_margin: float | None
    min_independent_units: int


def decision_kwargs_from_contract(contract: EvaluationContract) -> ContractDecisionKwargs:
    """Derive Plan v4 decision-rule kwargs strictly from an EvaluationContract.

    Preserves directional ``0.0`` (or explicit ``minimum_meaningful_effect``) when
    ``contract.inference.test_family == 'directional'`` and preserves
    ``equivalence_margin`` when ``test_family == 'equivalence'``.
    """
    raw_family = str(contract.inference.test_family).strip().lower()
    if raw_family == "equivalence":
        if contract.inference.equivalence_margin is None:
            raise ValueError(
                f"Contract '{contract.contract_id}' declares test_family='equivalence' "
                "without an equivalence_margin."
            )
        return {
            "primary_rule": "equivalence",
            "decision_threshold": float(contract.decision.minimum_meaningful_effect),
            "equivalence_margin": float(contract.inference.equivalence_margin),
            "min_independent_units": int(contract.inference.minimum_independent_units),
        }
    if raw_family == "directional":
        return {
            "primary_rule": "directional",
            "decision_threshold": float(contract.decision.minimum_meaningful_effect),
            "equivalence_margin": (
                float(contract.inference.equivalence_margin)
                if contract.inference.equivalence_margin is not None
                else None
            ),
            "min_independent_units": int(contract.inference.minimum_independent_units),
        }
    raise ValueError(
        f"Unsupported contract.inference.test_family={contract.inference.test_family!r} "
        f"in contract '{contract.contract_id}'; expected 'directional' or 'equivalence'."
    )


def format_ci_label(alpha: float = 0.05) -> str:
    """Derive the confidence interval percentage label dynamically from alpha."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    pct = (1.0 - float(alpha)) * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-6:
        return f"{rounded}% CI"
    return f"{pct:.1f}% CI"


def _format_interval(
    effect: float | None,
    ci_low: float | None,
    ci_high: float | None,
    units: str,
    *,
    alpha: float = 0.05,
) -> str:
    if effect is None or ci_low is None or ci_high is None:
        return f"no finite paired interval ({units})"
    return f"effect {effect:+.4f} {units} ({format_ci_label(alpha)} [{ci_low:+.4f}, {ci_high:+.4f}])"


def render_allowed_wording(
    *,
    decision: ClaimDecision,
    run_id: str,
    contract_digest: str,
    evidence_level: EvidenceLevel,
    study_status: StudyStatus,
    availability_mode: AvailabilityMode,
    candidate_name: str,
    baseline_name: str,
    metric_name: str,
    metric_units: str,
    alpha: float = 0.05,
) -> str:
    """Generate strict Plan v4 allowed claim text with full provenance tag."""
    epistemic = (
        "Exploratory historical audit"
        if study_status == StudyStatus.EXPLORATORY
        else "Confirmatory locked evaluation"
    )
    avail_clause = {
        AvailabilityMode.ARCHIVE_VERIFIED: "archive-verified timing",
        AvailabilityMode.MODELLED_LATENCY: "modelled-latency timing (not observed operational access)",
        AvailabilityMode.UNKNOWN: "unknown/retrospective timing (retrospective description only)",
    }[availability_mode]
    interval_str = _format_interval(
        decision.oriented_effect, decision.ci_low, decision.ci_high, metric_units, alpha=alpha
    )
    tag = (
        f"[claim_id={decision.claim_id} | contract={contract_digest[:12]} "
        f"| level={evidence_level.value} | run={run_id}]"
    )

    if decision.state == ClaimState.INVALID_EVALUATION:
        reasons = ", ".join(decision.blocking_reasons) or "unspecified_check_failure"
        return (
            f"{epistemic}: INVALID_EVALUATION for {candidate_name} vs {baseline_name} on "
            f"{metric_name} ({avail_clause}) — blocked by {reasons}. Diagnostic preserved; "
            f"no skill claim is supported. {tag}"
        )

    if decision.state == ClaimState.FORECAST_NO_TRUTH:
        return (
            f"{epistemic}: FORECAST_NO_TRUTH — Experimental scenario — no observed outcome "
            f"for {candidate_name} vs {baseline_name} on {metric_name} ({avail_clause}). "
            f"No skill verdict or verification is available. {tag}"
        )

    if decision.state == ClaimState.INSUFFICIENT_EVIDENCE:
        reasons = ", ".join(decision.blocking_reasons) or "missing_required_evidence"
        return (
            f"{epistemic}: INSUFFICIENT_EVIDENCE for {candidate_name} vs {baseline_name} on "
            f"{metric_name} ({avail_clause}) — blocked by {reasons}. {tag}"
        )

    if decision.state == ClaimState.PRACTICALLY_EQUIVALENT:
        margin = decision.equivalence_margin or 0.0
        return (
            f"{epistemic}: PRACTICALLY_EQUIVALENT for {candidate_name} vs {baseline_name} on "
            f"{metric_name} ({avail_clause}; {interval_str} lies wholly inside prespecified "
            f"equivalence margin +/-{margin:.4f} {metric_units}). {tag}"
        )

    if decision.state == ClaimState.SUPERIOR:
        return (
            f"{epistemic}: SUPERIOR for {candidate_name} over {baseline_name} on "
            f"{metric_name} ({avail_clause}; {interval_str} lies wholly above "
            f"+{decision.decision_threshold:.4f} {metric_units}). {tag}"
        )

    if decision.state == ClaimState.INFERIOR:
        return (
            f"{epistemic}: INFERIOR for {candidate_name} relative to {baseline_name} on "
            f"{metric_name} ({avail_clause}; {interval_str} lies wholly below "
            f"-{decision.decision_threshold:.4f} {metric_units}). {tag}"
        )

    return (
        f"{epistemic}: INCONCLUSIVE for {candidate_name} vs {baseline_name} on "
        f"{metric_name} ({avail_clause}; {interval_str} does not clear threshold "
        f"+/-{decision.decision_threshold:.4f} {metric_units}); this does not establish "
        f"practical equivalence or a tie. {tag}"
    )


def build_default_limitations(
    *,
    state: ClaimState,
    study_status: StudyStatus,
    evidence_level: EvidenceLevel,
    availability_mode: AvailabilityMode,
    extra_limitations: Sequence[str] = (),
) -> tuple[str, ...]:
    """Assemble explicit 'What this does not show' limitations for a claim."""
    items: list[str] = []
    if study_status == StudyStatus.EXPLORATORY:
        items.append(
            "Does not establish confirmatory efficacy on fresh unseen incidents; historical California evaluations are exploratory."
        )
    items.append(
        "Does not provide operational certification or incident-response dispatch recommendations."
    )
    if evidence_level == EvidenceLevel.L1_INTEGRITY:
        items.append(
            "L1 integrity verifies file hashes only and does not recompute metrics, refit models, or authenticate provenance."
        )
    elif evidence_level == EvidenceLevel.L2_METRIC_REPLAY:
        items.append(
            "L2 metric replay verifies scoring over archived predictions only; upstream model fitting and feature generation were not replayed."
        )
    elif evidence_level == EvidenceLevel.L3_MODEL_REPLAY:
        items.append(
            "L3 model replay refits from cached features/inputs only; raw upstream raster extraction (L4) and independent external replication (L5) are not established."
        )
    elif evidence_level == EvidenceLevel.L4_PIPELINE_REPLAY:
        items.append(
            "L4 pipeline replay does not constitute independent external replication (L5)."
        )

    if availability_mode == AvailabilityMode.MODELLED_LATENCY:
        items.append(
            "Modelled latency relies on declared delay assumptions and does not prove observed real-time operational availability."
        )
    elif availability_mode == AvailabilityMode.UNKNOWN:
        items.append(
            "Unknown/retrospective source timing permits retrospective description only and cannot support operational lead-time claims."
        )

    if state == ClaimState.INCONCLUSIVE:
        items.append(
            "An inconclusive or zero-crossing confidence interval does not demonstrate practical equivalence or a tie."
        )
    elif state == ClaimState.FORECAST_NO_TRUTH:
        items.append(
            "Experimental scenario with no observed ground truth; forecast skill is unverified."
        )

    for note in extra_limitations:
        cleaned = note.strip()
        if cleaned and cleaned not in items:
            items.append(cleaned)
    return tuple(items)


def build_claim_record(
    *,
    claim_id: str,
    run_id: str,
    study_id: str,
    contract_digest: str,
    evidence_level: EvidenceLevel,
    study_status: StudyStatus,
    availability_mode: AvailabilityMode,
    candidate_name: str,
    baseline_name: str,
    metric_name: str,
    metric_units: str,
    metric_direction: MetricDirection | None = None,
    alpha: float = 0.05,
    required_checks: dict[str, CheckStatus] | None = None,
    protocol_violations: Sequence[str] = (),
    has_observed_truth: bool = True,
    missing_evidence_reasons: Sequence[str] = (),
    oriented_effect: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    primary_rule: DecisionRuleMode = "directional",
    decision_threshold: float = 0.0,
    equivalence_margin: float | None = None,
    n_independent_units: int | None = None,
    min_independent_units: int | None = None,
    extra_limitations: Sequence[str] = (),
) -> ClaimRecord:
    """Evaluate Plan v4 statistical decision rules and build a traceable ClaimRecord."""
    decision = evaluate_claim_decision(
        claim_id=claim_id,
        required_checks=required_checks,
        protocol_violations=protocol_violations,
        has_observed_truth=has_observed_truth,
        missing_evidence_reasons=missing_evidence_reasons,
        oriented_effect=oriented_effect,
        ci_low=ci_low,
        ci_high=ci_high,
        primary_rule=primary_rule,
        decision_threshold=decision_threshold,
        equivalence_margin=equivalence_margin,
        n_independent_units=n_independent_units,
        min_independent_units=min_independent_units,
        is_exploratory=(study_status == StudyStatus.EXPLORATORY),
    )

    wording = render_allowed_wording(
        decision=decision,
        run_id=run_id,
        contract_digest=contract_digest,
        evidence_level=evidence_level,
        study_status=study_status,
        availability_mode=availability_mode,
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        metric_name=metric_name,
        metric_units=metric_units,
        alpha=alpha,
    )
    limitations = build_default_limitations(
        state=decision.state,
        study_status=study_status,
        evidence_level=evidence_level,
        availability_mode=availability_mode,
        extra_limitations=extra_limitations,
    )

    return ClaimRecord(
        claim_id=decision.claim_id,
        run_id=run_id,
        study_id=study_id,
        contract_digest=contract_digest,
        evidence_level=evidence_level,
        study_status=study_status,
        availability_mode=availability_mode,
        state=decision.state,
        primary_rule=decision.primary_rule,
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        metric_name=metric_name,
        metric_units=metric_units,
        metric_direction=metric_direction,
        alpha=alpha,
        oriented_effect=decision.oriented_effect,
        ci_low=decision.ci_low,
        ci_high=decision.ci_high,
        decision_threshold=decision.decision_threshold,
        equivalence_margin=decision.equivalence_margin,
        n_independent_units=decision.n_independent_units,
        min_independent_units=decision.min_independent_units,
        blocking_reasons=tuple(decision.blocking_reasons),
        allowed_wording=wording,
        what_this_does_not_show=limitations,
    )


def build_claims_document(
    *,
    run_id: str,
    study_id: str,
    contract_digest: str,
    evidence_level: EvidenceLevel,
    claims: Sequence[ClaimRecord],
    discrepancies: Sequence[DiscrepancyRecord] = (),
    extra_limitations: Sequence[str] = (),
) -> ClaimsDocument:
    """Assemble a deterministically ordered ClaimsDocument."""
    ordered_claims = tuple(sorted(claims, key=lambda c: c.claim_id))
    ordered_disc = tuple(sorted(discrepancies, key=lambda d: (d.claim_id, d.discrepancy_id)))

    merged_limits: list[str] = []
    for claim in ordered_claims:
        for lim in claim.what_this_does_not_show:
            if lim not in merged_limits:
                merged_limits.append(lim)
    for lim in extra_limitations:
        cleaned = lim.strip()
        if cleaned and cleaned not in merged_limits:
            merged_limits.append(cleaned)
    if not merged_limits:
        merged_limits.append(
            "Does not provide operational certification or confirmatory validation on unseen fires."
        )

    return ClaimsDocument(
        run_id=run_id,
        study_id=study_id,
        contract_digest=contract_digest,
        evidence_level=evidence_level,
        claims=ordered_claims,
        discrepancies=ordered_disc,
        what_this_does_not_show=tuple(merged_limits),
    )
