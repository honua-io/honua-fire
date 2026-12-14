"""M4 Independent Blind Evaluation Harness & Protocol (Plan v4 Section 1 M4 & Section 6).

Freezes a release candidate and acceptance rules before loading an external
reviewer's withheld fault and clean-control manifest, computes detection rates
by fault family (G1-G6), false-positive rates, missed faults, unassessable
cases, environment failures, review duration, and head-to-head comparisons
against ordinary metric-only reproduction (L2) on the exact same cases.

Key scientific-integrity invariants enforced in code:
- ``independent_validation_status`` defaults to ``PENDING_EXTERNAL_REVIEWER``;
  an author can NEVER flip an "independent" flag on a self-authored run.
- Zero denominators yield ``None`` (never ``0.0``).
- The first evaluation attempt for a frozen release + manifest is published
  immutably before any tuning; subsequent tuning runs are logged separately.
- Disclosed cases are retired into the regression suite and cannot be reused
  as blind cases in subsequent rounds, while fresh unseen slots are reserved.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from honua_fire.contracts import CheckFamily, ClaimState, sha256_canonical


class SelfCertificationError(ValueError):
    """Raised when an author or unauthenticated actor attempts to claim independent validation."""


class ImmutableAttemptError(ValueError):
    """Raised when code attempts to mutate or overwrite a published first-attempt evaluation."""


class BlindProtocolViolationError(ValueError):
    """Raised when blind evaluation rules (freeze ordering or retired-case reuse) are violated."""


class IndependentValidationStatus(StrEnum):
    """Epistemic status of external independent validation (Plan v4 Section 1 M4)."""

    PENDING_EXTERNAL_REVIEWER = "PENDING_EXTERNAL_REVIEWER"
    EXTERNAL_EVIDENCE_LINKED = "EXTERNAL_EVIDENCE_LINKED"


CaseOrigin = Literal[
    "historical_failure",
    "synthetic_reconstruction",
    "realistic_clean_alternative",
    "previously_unseen_fault",
]

InjectionStage = Literal[
    "input",
    "availability",
    "fit",
    "calibrate",
    "predict",
    "decide",
    "scoring",
    "interpretation",
    "none",
]

CaseSlotStatus = Literal[
    "unseen_reserved",
    "active_blind",
    "retired_to_regression",
]

AssessmentStatus = Literal[
    "ASSESSED",
    "UNASSESSABLE",
    "ENVIRONMENT_FAILURE",
]


class RateWithDenominator(BaseModel):
    """Exact typed rate preserving denominator discipline (None on 0/0, never 0.0)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @classmethod
    def from_counts(cls, numerator: int, denominator: int) -> RateWithDenominator:
        if numerator < 0 or denominator < 0:
            raise ValueError("Counts must be non-negative.")
        if numerator > denominator:
            raise ValueError(f"Numerator ({numerator}) cannot exceed denominator ({denominator}).")
        rate = None if denominator == 0 else round(numerator / denominator, 6)
        return cls(numerator=numerator, denominator=denominator, rate=rate)

    def format_summary(self) -> str:
        if self.rate is None:
            return f"N/A ({self.numerator}/{self.denominator})"
        return f"{self.rate * 100:.1f}% ({self.numerator}/{self.denominator})"


class ReleaseCandidateFreeze(BaseModel):
    """Immutable snapshot of release candidate code and acceptance rules frozen before disclosure."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.m4_freeze.v1"
    release_version: str = Field(min_length=1)
    code_digest: str = Field(min_length=8)
    frozen_at_utc: str = Field(min_length=10)
    acceptance_rules: dict[str, Any] = Field(min_length=1)
    author_identities: tuple[str, ...] = Field(min_length=1)
    author_organizations: tuple[str, ...] = ()
    freeze_digest: str | None = None

    @model_validator(mode="after")
    def _compute_and_verify_digest(self) -> ReleaseCandidateFreeze:
        payload = self.model_dump(mode="json", exclude={"freeze_digest"})
        computed = sha256_canonical(payload)
        if self.freeze_digest is None:
            object.__setattr__(self, "freeze_digest", computed)
        elif self.freeze_digest != computed:
            raise ValueError(
                f"freeze_digest mismatch: declared {self.freeze_digest} != computed {computed}."
            )
        return self

    def normalized_authors(self) -> frozenset[str]:
        return frozenset(a.strip().lower() for a in self.author_identities if a.strip())

    def normalized_orgs(self) -> frozenset[str]:
        return frozenset(o.strip().lower() for o in self.author_organizations if o.strip())


class BlindCaseSpec(BaseModel):
    """Specification of one withheld fault or clean control submitted by a reviewer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    pair_id: str | None = None
    title: str = Field(min_length=1)
    origin: CaseOrigin
    is_clean_control: bool
    fault_family: CheckFamily | None = None
    injection_stage: InjectionStage
    expected_finding: str = Field(min_length=1)
    affected_claim: ClaimState
    permitted_unaffected_outputs: tuple[str, ...] = ()
    slot_status: CaseSlotStatus = "active_blind"
    description: str = ""

    @model_validator(mode="after")
    def _validate_fault_vs_clean_invariants(self) -> BlindCaseSpec:
        if not self.is_clean_control:
            if self.fault_family is None:
                raise ValueError(
                    f"Fault case '{self.case_id}' must declare a fault_family (G1-G6)."
                )
            if self.injection_stage == "none":
                raise ValueError(
                    f"Fault case '{self.case_id}' must declare a non-'none' injection_stage."
                )
        else:
            if self.injection_stage != "none":
                raise ValueError(
                    f"Clean control '{self.case_id}' must have injection_stage='none'."
                )
        return self


class BlindCaseManifest(BaseModel):
    """Withheld evaluation manifest containing faults, clean controls, and reserved unseen slots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.m4_blind_manifest.v1"
    manifest_id: str = Field(min_length=1)
    reviewer_id: str = Field(min_length=1)
    reviewer_organization: str = Field(min_length=1)
    disclosed_at_utc: str | None = None
    external_attestation_digest: str | None = None
    cases: tuple[BlindCaseSpec, ...] = Field(min_length=1)
    reserved_unseen_slot_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_unique_case_ids(self) -> BlindCaseManifest:
        seen: set[str] = set()
        for case in self.cases:
            if case.case_id in seen:
                raise ValueError(f"Duplicate case_id '{case.case_id}' in BlindCaseManifest.")
            seen.add(case.case_id)
        overlap = seen & set(self.reserved_unseen_slot_ids)
        if overlap:
            raise ValueError(
                f"Reserved unseen slots overlap active/declared cases: {sorted(overlap)}."
            )
        return self

    def manifest_sha256(self) -> str:
        return sha256_canonical(self.model_dump(mode="json"))

    def active_cases(self) -> tuple[BlindCaseSpec, ...]:
        return tuple(c for c in self.cases if c.slot_status == "active_blind")


class BlindCaseOutcome(BaseModel):
    """Recorded execution outcome for one blind case under honua-fire vs ordinary L2 metric replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    assessment_status: AssessmentStatus = "ASSESSED"
    honua_detected_fault: bool | None = None
    honua_finding: str | None = None
    honua_matched_reason: bool = False
    metric_only_detected_fault: bool | None = None
    metric_only_finding: str | None = None
    review_duration_seconds: float = Field(ge=0.0)
    environment_error: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_outcome_fields(self) -> BlindCaseOutcome:
        if self.assessment_status == "ASSESSED":
            if self.honua_detected_fault is None:
                raise ValueError(
                    f"Assessed case '{self.case_id}' must specify honua_detected_fault."
                )
        elif self.assessment_status == "ENVIRONMENT_FAILURE":
            if not (self.environment_error and self.environment_error.strip()):
                raise ValueError(
                    f"ENVIRONMENT_FAILURE case '{self.case_id}' must record environment_error."
                )
        return self


class FamilyDetectionSummary(BaseModel):
    """Per-fault-family detection statistics (G1-G6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: CheckFamily
    total_fault_cases: int
    assessed_fault_cases: int
    detected_for_intended_reason: int
    detection_rate: RateWithDenominator
    missed_case_ids: tuple[str, ...] = ()
    unassessable_case_ids: tuple[str, ...] = ()


class MetricComparisonSummary(BaseModel):
    """Head-to-head comparison of honua-fire vs ordinary L2 metric-only reproduction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shared_assessed_faults: int
    honua_fault_detection: RateWithDenominator
    metric_only_fault_detection: RateWithDenominator
    detection_lift: float | None
    caught_by_honua_only: tuple[str, ...] = ()
    caught_by_metric_only: tuple[str, ...] = ()
    caught_by_both: tuple[str, ...] = ()
    missed_by_both: tuple[str, ...] = ()
    shared_assessed_clean: int
    honua_false_positive_rate: RateWithDenominator
    metric_only_false_positive_rate: RateWithDenominator


class BlindEvalReport(BaseModel):
    """Complete M4 blind evaluation report with explicit denominators and anti-self-certification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.m4_blind_report.v1"
    release_version: str
    freeze_digest: str
    manifest_id: str
    manifest_digest: str
    reviewer_id: str
    reviewer_organization: str
    independent_validation_status: IndependentValidationStatus
    independence_rationale: str
    attempt_number: int = Field(ge=1)
    attempt_label: Literal["first_attempt_pre_tuning", "post_tuning_followup"]

    total_cases: int
    assessed_cases: int
    assessed_fault_cases: int
    assessed_clean_cases: int

    overall_detection_rate: RateWithDenominator
    false_positive_rate: RateWithDenominator
    by_fault_family: dict[str, FamilyDetectionSummary]

    missed_faults: tuple[str, ...]
    false_positives: tuple[str, ...]
    unassessable_cases: tuple[str, ...]
    environment_failures: tuple[str, ...]

    total_review_duration_seconds: float
    median_review_duration_seconds: float | None
    comparison_vs_metric_only: MetricComparisonSummary

    reserved_unseen_slot_count: int
    what_this_does_not_show: tuple[str, ...]

    def report_sha256(self) -> str:
        return sha256_canonical(self.model_dump(mode="json"))

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent, sort_keys=False)

    def to_markdown(self) -> str:
        comp = self.comparison_vs_metric_only
        lift_str = "N/A" if comp.detection_lift is None else f"{comp.detection_lift * 100:+.1f} pp"
        median_str = (
            "N/A"
            if self.median_review_duration_seconds is None
            else f"{self.median_review_duration_seconds:.1f}s"
        )
        lines: list[str] = [
            f"# honua-fire M4 Blind Evaluation Report (`{self.release_version}`)",
            "",
            f"- **Independent validation status:** `{self.independent_validation_status.value}`",
            f"- **Rationale:** {self.independence_rationale}",
            f"- **Attempt:** #{self.attempt_number} (`{self.attempt_label}`)",
            f"- **Freeze digest:** `{self.freeze_digest[:16]}` | **Manifest digest:** `{self.manifest_digest[:16]}`",
            f"- **Overall fault detection rate:** {self.overall_detection_rate.format_summary()}",
            f"- **Clean-control false-positive rate:** {self.false_positive_rate.format_summary()}",
            f"- **Unassessable cases:** {len(self.unassessable_cases)} | **Environment failures:** {len(self.environment_failures)}",
            f"- **Review duration:** total {self.total_review_duration_seconds:.1f}s (median {median_str})",
            f"- **Reserved unseen slots for future rounds:** {self.reserved_unseen_slot_count}",
            "",
            "## Detection Rate by Fault Family (G1-G6)",
            "",
            "| Fault Family | Assessed Faults | Detected (Intended Reason) | Detection Rate | Missed |",
            "|---|---:|---:|---:|---|",
        ]
        for family_key in sorted(self.by_fault_family):
            summary = self.by_fault_family[family_key]
            missed_text = ", ".join(summary.missed_case_ids) if summary.missed_case_ids else "None"
            lines.append(
                f"| `{family_key}` | {summary.assessed_fault_cases} | "
                f"{summary.detected_for_intended_reason} | "
                f"{summary.detection_rate.format_summary()} | {missed_text} |"
            )

        lines.extend(
            [
                "",
                "## Head-to-Head vs Ordinary Metric-Only Reproduction (L2)",
                "",
                f"- **honua-fire fault detection:** {comp.honua_fault_detection.format_summary()}",
                f"- **Metric-only (L2) fault detection:** {comp.metric_only_fault_detection.format_summary()}",
                f"- **Detection lift (honua-fire minus L2):** {lift_str}",
                f"- **Caught by honua-fire only:** {', '.join(comp.caught_by_honua_only) or 'None'}",
                f"- **Caught by metric-only only:** {', '.join(comp.caught_by_metric_only) or 'None'}",
                f"- **Missed by both:** {', '.join(comp.missed_by_both) or 'None'}",
                f"- **False-positive rate (honua-fire vs L2):** {comp.honua_false_positive_rate.format_summary()} vs {comp.metric_only_false_positive_rate.format_summary()}",
                "",
                "## What This Does Not Show",
                "",
            ]
        )
        for item in self.what_this_does_not_show:
            lines.append(f"- {item}")
        return "\n".join(lines) + "\n"


class AttemptLedgerEntry(BaseModel):
    """Append-only immutable record of a published M4 evaluation attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.m4_attempt_ledger.v1"
    attempt_number: int = Field(ge=1)
    is_first_attempt: bool
    freeze_digest: str
    manifest_digest: str
    report_digest: str
    published_at_utc: str
    report: BlindEvalReport


class CaseLifecycleRegistry(BaseModel):
    """Tracks disclosed cases retired to regression and fresh unseen slots reserved for future rounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.m4_case_lifecycle.v1"
    retired_regression_case_ids: tuple[str, ...] = ()
    reserved_unseen_slot_ids: tuple[str, ...] = ()

    @field_validator("retired_regression_case_ids", "reserved_unseen_slot_ids")
    @classmethod
    def _sort_unique(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(set(values)))


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "evals" / "m4_blind_protocol" / "schema_example.yaml").is_file():
            return parent
    packaged = here.parent / "_data"
    if (packaged / "evals" / "m4_blind_protocol" / "schema_example.yaml").is_file():
        return packaged
    return here.parents[min(5, len(here.parents) - 1)]


def default_m4_schema_example_path() -> Path:
    """Return the repo-relative path to evals/m4_blind_protocol/schema_example.yaml."""
    return _repo_root() / "evals" / "m4_blind_protocol" / "schema_example.yaml"


def load_blind_manifest(path: Path | str) -> BlindCaseManifest:
    """Load and validate a BlindCaseManifest from YAML using yaml.safe_load."""
    resolved = Path(path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}.")
    return BlindCaseManifest.model_validate(raw)


def _parse_iso_utc(ts: str) -> datetime:
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _resolve_independence(
    freeze: ReleaseCandidateFreeze,
    manifest: BlindCaseManifest,
    *,
    claim_independent: bool,
) -> tuple[IndependentValidationStatus, str]:
    """Enforce Plan v4 anti-self-certification invariant for M4 independent validation."""
    reviewer_norm = manifest.reviewer_id.strip().lower()
    org_norm = manifest.reviewer_organization.strip().lower()
    is_author = reviewer_norm in freeze.normalized_authors()
    is_same_org = bool(freeze.normalized_orgs()) and org_norm in freeze.normalized_orgs()
    has_attestation = bool(
        manifest.external_attestation_digest
        and len(manifest.external_attestation_digest.strip()) >= 16
    )

    if is_author or is_same_org:
        reason = (
            f"Reviewer '{manifest.reviewer_id}' ({manifest.reviewer_organization}) overlaps "
            "release-candidate authors/organization; self-evaluation can never be labeled independent."
        )
        if claim_independent:
            raise SelfCertificationError(reason)
        return IndependentValidationStatus.PENDING_EXTERNAL_REVIEWER, reason

    if not has_attestation:
        reason = (
            "No external reviewer attestation digest is linked; independent validation remains "
            "PENDING_EXTERNAL_REVIEWER until verifiable external evidence exists."
        )
        if claim_independent:
            raise SelfCertificationError(reason)
        return IndependentValidationStatus.PENDING_EXTERNAL_REVIEWER, reason

    if not claim_independent:
        return (
            IndependentValidationStatus.PENDING_EXTERNAL_REVIEWER,
            "Independent validation defaults to PENDING_EXTERNAL_REVIEWER unless an external "
            "reviewer links external attestation evidence and confirms external review.",
        )

    return (
        IndependentValidationStatus.EXTERNAL_EVIDENCE_LINKED,
        f"Disjoint external reviewer '{manifest.reviewer_id}' ({manifest.reviewer_organization}) "
        f"linked external attestation digest '{manifest.external_attestation_digest[:16]}...'.",
    )


def evaluate_blind_suite(
    freeze: ReleaseCandidateFreeze,
    manifest: BlindCaseManifest,
    outcomes: Sequence[BlindCaseOutcome],
    *,
    claim_independent: bool = False,
    attempt_number: int = 1,
    retired_case_ids: Iterable[str] = (),
) -> BlindEvalReport:
    """Evaluate a frozen release candidate against an external reviewer's withheld manifest."""
    if attempt_number < 1:
        raise ValueError("attempt_number must be >= 1.")

    # Verify freeze happened before manifest disclosure when disclosure timestamp is recorded.
    if manifest.disclosed_at_utc is not None:
        if _parse_iso_utc(freeze.frozen_at_utc) > _parse_iso_utc(manifest.disclosed_at_utc):
            raise BlindProtocolViolationError(
                f"Release candidate freeze ({freeze.frozen_at_utc}) post-dates manifest "
                f"disclosure ({manifest.disclosed_at_utc}); rules must be frozen before disclosure."
            )

    active_cases = manifest.active_cases()
    if not active_cases:
        raise BlindProtocolViolationError("Manifest contains no active_blind cases to evaluate.")

    # Refuse evaluating any previously retired regression case as a fresh blind case.
    retired_set = set(retired_case_ids)
    reused_retired = sorted(c.case_id for c in active_cases if c.case_id in retired_set)
    if reused_retired:
        raise BlindProtocolViolationError(
            f"Disclosed/retired regression cases cannot be reused as blind cases: {reused_retired}."
        )

    indep_status, indep_rationale = _resolve_independence(
        freeze, manifest, claim_independent=claim_independent
    )

    outcomes_by_id: dict[str, BlindCaseOutcome] = {}
    for outcome in outcomes:
        if outcome.case_id in outcomes_by_id:
            raise ValueError(f"Duplicate outcome for case_id '{outcome.case_id}'.")
        outcomes_by_id[outcome.case_id] = outcome

    assessed_faults = 0
    detected_faults = 0
    assessed_clean = 0
    false_positives: list[str] = []
    missed_faults: list[str] = []
    unassessable_cases: list[str] = []
    environment_failures: list[str] = []
    durations: list[float] = []

    family_buckets: dict[CheckFamily, list[tuple[BlindCaseSpec, BlindCaseOutcome | None]]] = {
        fam: [] for fam in CheckFamily
    }

    # Head-to-head tracking against ordinary L2 metric-only reproduction.
    shared_faults = 0
    honua_shared_fault_hits = 0
    metric_shared_fault_hits = 0
    caught_honua_only: list[str] = []
    caught_metric_only: list[str] = []
    caught_both: list[str] = []
    missed_both: list[str] = []

    shared_clean = 0
    honua_shared_fp = 0
    metric_shared_fp = 0

    for case in active_cases:
        outcome = outcomes_by_id.get(case.case_id)
        if not case.is_clean_control and case.fault_family is not None:
            family_buckets[case.fault_family].append((case, outcome))

        if outcome is None:
            unassessable_cases.append(case.case_id)
            continue

        durations.append(outcome.review_duration_seconds)

        if outcome.assessment_status == "UNASSESSABLE":
            unassessable_cases.append(case.case_id)
            continue
        if outcome.assessment_status == "ENVIRONMENT_FAILURE":
            environment_failures.append(case.case_id)
            continue

        # ASSESSED case
        if case.is_clean_control:
            assessed_clean += 1
            honua_fp = bool(outcome.honua_detected_fault)
            if honua_fp:
                false_positives.append(case.case_id)
            if outcome.metric_only_detected_fault is not None:
                shared_clean += 1
                if honua_fp:
                    honua_shared_fp += 1
                if outcome.metric_only_detected_fault:
                    metric_shared_fp += 1
        else:
            assessed_faults += 1
            # Plan v4 Sec 5: fault passes ONLY if detected for the intended reason.
            honua_hit = bool(outcome.honua_detected_fault) and outcome.honua_matched_reason
            if honua_hit:
                detected_faults += 1
            else:
                missed_faults.append(case.case_id)

            if outcome.metric_only_detected_fault is not None:
                shared_faults += 1
                metric_hit = bool(outcome.metric_only_detected_fault)
                if honua_hit:
                    honua_shared_fault_hits += 1
                if metric_hit:
                    metric_shared_fault_hits += 1
                if honua_hit and metric_hit:
                    caught_both.append(case.case_id)
                elif honua_hit and not metric_hit:
                    caught_honua_only.append(case.case_id)
                elif metric_hit and not honua_hit:
                    caught_metric_only.append(case.case_id)
                else:
                    missed_both.append(case.case_id)

    by_fault_family: dict[str, FamilyDetectionSummary] = {}
    for family in CheckFamily:
        entries = family_buckets[family]
        fam_assessed = 0
        fam_detected = 0
        fam_missed: list[str] = []
        fam_unassessable: list[str] = []
        for case, outcome in entries:
            if outcome is None or outcome.assessment_status != "ASSESSED":
                fam_unassessable.append(case.case_id)
                continue
            fam_assessed += 1
            if bool(outcome.honua_detected_fault) and outcome.honua_matched_reason:
                fam_detected += 1
            else:
                fam_missed.append(case.case_id)

        by_fault_family[family.value] = FamilyDetectionSummary(
            family=family,
            total_fault_cases=len(entries),
            assessed_fault_cases=fam_assessed,
            detected_for_intended_reason=fam_detected,
            detection_rate=RateWithDenominator.from_counts(fam_detected, fam_assessed),
            missed_case_ids=tuple(fam_missed),
            unassessable_case_ids=tuple(fam_unassessable),
        )

    honua_comp_rate = RateWithDenominator.from_counts(honua_shared_fault_hits, shared_faults)
    metric_comp_rate = RateWithDenominator.from_counts(metric_shared_fault_hits, shared_faults)
    lift: float | None = None
    if honua_comp_rate.rate is not None and metric_comp_rate.rate is not None:
        lift = round(honua_comp_rate.rate - metric_comp_rate.rate, 6)

    comparison = MetricComparisonSummary(
        shared_assessed_faults=shared_faults,
        honua_fault_detection=honua_comp_rate,
        metric_only_fault_detection=metric_comp_rate,
        detection_lift=lift,
        caught_by_honua_only=tuple(caught_honua_only),
        caught_by_metric_only=tuple(caught_metric_only),
        caught_by_both=tuple(caught_both),
        missed_by_both=tuple(missed_both),
        shared_assessed_clean=shared_clean,
        honua_false_positive_rate=RateWithDenominator.from_counts(honua_shared_fp, shared_clean),
        metric_only_false_positive_rate=RateWithDenominator.from_counts(
            metric_shared_fp, shared_clean
        ),
    )

    total_duration = round(sum(durations), 4)
    median_duration = round(statistics.median(durations), 4) if durations else None

    caveats = [
        "Detection rates apply only to the disclosed fault families and clean controls assessed in this manifest.",
        "Any disclosed case must be retired to the regression suite and cannot be reused to measure blind generalization.",
    ]
    if indep_status == IndependentValidationStatus.PENDING_EXTERNAL_REVIEWER:
        caveats.insert(
            0,
            "Independent external validation remains PENDING_EXTERNAL_REVIEWER; broader effectiveness claims depend on external evidence.",
        )

    assert freeze.freeze_digest is not None
    return BlindEvalReport(
        release_version=freeze.release_version,
        freeze_digest=freeze.freeze_digest,
        manifest_id=manifest.manifest_id,
        manifest_digest=manifest.manifest_sha256(),
        reviewer_id=manifest.reviewer_id,
        reviewer_organization=manifest.reviewer_organization,
        independent_validation_status=indep_status,
        independence_rationale=indep_rationale,
        attempt_number=attempt_number,
        attempt_label="first_attempt_pre_tuning" if attempt_number == 1 else "post_tuning_followup",
        total_cases=len(active_cases),
        assessed_cases=assessed_faults + assessed_clean,
        assessed_fault_cases=assessed_faults,
        assessed_clean_cases=assessed_clean,
        overall_detection_rate=RateWithDenominator.from_counts(detected_faults, assessed_faults),
        false_positive_rate=RateWithDenominator.from_counts(len(false_positives), assessed_clean),
        by_fault_family=by_fault_family,
        missed_faults=tuple(missed_faults),
        false_positives=tuple(false_positives),
        unassessable_cases=tuple(unassessable_cases),
        environment_failures=tuple(environment_failures),
        total_review_duration_seconds=total_duration,
        median_review_duration_seconds=median_duration,
        comparison_vs_metric_only=comparison,
        reserved_unseen_slot_count=len(manifest.reserved_unseen_slot_ids),
        what_this_does_not_show=tuple(caveats),
    )


def load_attempt_ledger(ledger_path: Path | str) -> list[AttemptLedgerEntry]:
    """Read all immutable evaluation attempt records from an append-only JSONL ledger."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    entries: list[AttemptLedgerEntry] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        entries.append(AttemptLedgerEntry.model_validate(json.loads(stripped)))
    return entries


def publish_attempt(
    report: BlindEvalReport,
    ledger_path: Path | str,
    *,
    published_at_utc: str | None = None,
) -> AttemptLedgerEntry:
    """Publish an evaluation attempt immutably to an append-only JSONL ledger.

    Enforces Plan v4 Section 6: the first attempt (attempt_number=1) for a
    (freeze_digest, manifest_digest) pair is immutable once published and can
    never be overwritten or altered; post-tuning runs must increment
    attempt_number >= 2.
    """
    path = Path(ledger_path)
    existing = load_attempt_ledger(path)

    matching = [
        e
        for e in existing
        if e.freeze_digest == report.freeze_digest and e.manifest_digest == report.manifest_digest
    ]

    for prior in matching:
        if prior.attempt_number == report.attempt_number:
            raise ImmutableAttemptError(
                f"Attempt #{report.attempt_number} for freeze={report.freeze_digest[:12]} and "
                f"manifest={report.manifest_digest[:12]} is already immutably published "
                f"(digest={prior.report_digest[:12]}). Publish post-tuning reruns under a "
                "new higher attempt_number without mutating the first attempt."
            )

    if report.attempt_number > 1 and not any(p.attempt_number == 1 for p in matching):
        raise ImmutableAttemptError(
            "Cannot publish a post-tuning follow-up attempt before publishing immutable "
            "attempt_number=1 for this (freeze_digest, manifest_digest) pair."
        )

    timestamp = published_at_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = AttemptLedgerEntry(
        attempt_number=report.attempt_number,
        is_first_attempt=(report.attempt_number == 1),
        freeze_digest=report.freeze_digest,
        manifest_digest=report.manifest_digest,
        report_digest=report.report_sha256(),
        published_at_utc=timestamp,
        report=report,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry.model_dump(mode="json"), sort_keys=False) + "\n")
    return entry


def retire_disclosed_cases(
    manifest: BlindCaseManifest,
    *,
    existing_registry: CaseLifecycleRegistry | None = None,
    additional_reserved_slots: Sequence[str] = (),
) -> CaseLifecycleRegistry:
    """Retire disclosed active_blind cases into the regression suite and preserve fresh unseen slots."""
    prior_retired = set(existing_registry.retired_regression_case_ids) if existing_registry else set()
    prior_reserved = set(existing_registry.reserved_unseen_slot_ids) if existing_registry else set()

    newly_retired = {c.case_id for c in manifest.cases if c.slot_status != "unseen_reserved"}
    retired = prior_retired | newly_retired

    reserved = (prior_reserved | set(manifest.reserved_unseen_slot_ids) | set(additional_reserved_slots)) - retired
    return CaseLifecycleRegistry(
        retired_regression_case_ids=tuple(sorted(retired)),
        reserved_unseen_slot_ids=tuple(sorted(reserved)),
    )
