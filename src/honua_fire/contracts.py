"""Core immutable evaluation contracts, enums, and task applicability matrices."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContractMismatchError(ValueError):
    """Raised when attempting to compare evaluations with incompatible contracts."""

    def __init__(
        self,
        message: str,
        *,
        differences: dict[str, tuple[Any, Any]],
        left_digest: str,
        right_digest: str,
    ) -> None:
        super().__init__(message)
        self.differences = differences
        self.left_digest = left_digest
        self.right_digest = right_digest


class EvidenceLevel(StrEnum):
    """Achieved or feasible evidence reproduction level (Plan v4 Section 2)."""

    L1_INTEGRITY = "L1_INTEGRITY"
    L2_METRIC_REPLAY = "L2_METRIC_REPLAY"
    L3_MODEL_REPLAY = "L3_MODEL_REPLAY"
    L4_PIPELINE_REPLAY = "L4_PIPELINE_REPLAY"
    L5_INDEPENDENT_REPLICATION = "L5_INDEPENDENT_REPLICATION"

    @property
    def rank(self) -> int:
        return _EVIDENCE_RANK[self]

    def meets(self, required: EvidenceLevel) -> bool:
        return self.rank >= required.rank


_EVIDENCE_RANK: dict[EvidenceLevel, int] = {
    EvidenceLevel.L1_INTEGRITY: 1,
    EvidenceLevel.L2_METRIC_REPLAY: 2,
    EvidenceLevel.L3_MODEL_REPLAY: 3,
    EvidenceLevel.L4_PIPELINE_REPLAY: 4,
    EvidenceLevel.L5_INDEPENDENT_REPLICATION: 5,
}


class CheckStatus(StrEnum):
    """Outcome of an individual governance, physics, availability, or leakage check."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CheckFamily(StrEnum):
    """Six check families defined in Plan v4 Section 4."""

    G1_INPUTS = "G1_INPUTS"
    G2_PHYSICS = "G2_PHYSICS"
    G3_AVAILABILITY = "G3_AVAILABILITY"
    G4_LEAKAGE = "G4_LEAKAGE"
    G5_COMPARISON = "G5_COMPARISON"
    G6_INTERPRETATION = "G6_INTERPRETATION"


class CheckSeverity(StrEnum):
    """Distinguishes blocking required checks from advisory warnings/diagnostics."""

    REQUIRED = "REQUIRED"
    WARNING = "WARNING"
    DIAGNOSTIC = "DIAGNOSTIC"


class ClaimState(StrEnum):
    """Ordered scientific claim states defined in Plan v4 Section 4."""

    INVALID_EVALUATION = "INVALID_EVALUATION"
    FORECAST_NO_TRUTH = "FORECAST_NO_TRUTH"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    PRACTICALLY_EQUIVALENT = "PRACTICALLY_EQUIVALENT"
    SUPERIOR = "SUPERIOR"
    INFERIOR = "INFERIOR"
    INCONCLUSIVE = "INCONCLUSIVE"


class AvailabilityMode(StrEnum):
    """Source timing and operational availability provenance mode."""

    ARCHIVE_VERIFIED = "archive_verified"
    MODELLED_LATENCY = "modelled_latency"
    UNKNOWN = "unknown"


class StudyStatus(StrEnum):
    """Epistemic status of an evaluation (historical analyses are exploratory)."""

    EXPLORATORY = "exploratory"
    CONFIRMATORY = "confirmatory"


class MetricDirection(StrEnum):
    """Native optimization direction of a metric before orienting improvement positive."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


def canonical_json_dumps(payload: Any) -> str:
    """Serialize a JSON-compatible object deterministically with sorted keys."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_canonical(payload: Any) -> str:
    """Compute SHA-256 hex digest of canonically serialized JSON."""
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


class PopulationContract(BaseModel):
    """Contract group 1: population, units, labels, exclusions, and coverage policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    label_version: str = Field(min_length=1)
    ordered_unit_ids: tuple[str, ...] = ()
    unit_id_digest: str | None = None
    truth_hash: str = Field(min_length=1)
    eligible_roster: tuple[str, ...] = ()
    exclusions: dict[str, str] = Field(default_factory=dict)
    missing_data_rules: str = Field(min_length=1)
    coverage_policy: str = Field(min_length=1)

    @model_validator(mode="after")
    def _ensure_unit_digest(self) -> PopulationContract:
        if self.ordered_unit_ids:
            computed = sha256_canonical(list(self.ordered_unit_ids))
            if self.unit_id_digest is None:
                object.__setattr__(self, "unit_id_digest", computed)
            elif self.unit_id_digest != computed:
                raise ValueError(
                    f"PopulationContract unit_id_digest ({self.unit_id_digest}) does not match "
                    f"sha256_canonical(ordered_unit_ids) ({computed})."
                )
        return self


class TimeAndGeographyContract(BaseModel):
    """Contract group 2: scenario timing, cutoffs, availability mode, folds, and spatial buffers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str = Field(min_length=1)
    prediction_origin_per_unit: str = Field(min_length=1)
    cutoff: str = Field(min_length=1)
    horizon: str = Field(min_length=1)
    product_vintage: str = Field(min_length=1)
    availability_mode: AvailabilityMode
    folds: str = Field(min_length=1)
    incident_groups: tuple[str, ...] = ()
    spatial_buffers: str = "none"


class DecisionContract(BaseModel):
    """Contract group 3: comparator identity, budget, tie-breaking, thresholds, and fallback."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparator_id: str = Field(min_length=1)
    comparator_version: str = Field(min_length=1)
    candidate_id: str | None = None
    comparator_aliases: tuple[str, ...] = ()
    candidate_aliases: tuple[str, ...] = ()
    operating_budget: str = Field(min_length=1)
    tie_rule: str = "deterministic_id_order"
    thresholds: dict[str, Any] = Field(default_factory=dict)
    abstention_policy: str = "none"
    fallback_policy: str = "none"
    minimum_meaningful_effect: float = 0.0


class InferenceContract(BaseModel):
    """Contract group 4: metrics, units, aggregation, resampling, intervals, and test family."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_version: str = Field(min_length=1)
    units: str = Field(min_length=1)
    direction: MetricDirection
    weights: str = "equal_unit"
    aggregation: str = Field(min_length=1)
    resampling_unit: str = Field(min_length=1)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    n_bootstrap: int = Field(default=1000, ge=1)
    seed: int = 42
    interval_method: str = "paired_cluster_bootstrap"
    test_family: str = "directional"
    multiplicity_policy: str = "none"
    equivalence_margin: float | None = None
    minimum_independent_units: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def _validate_equivalence_margin(self) -> InferenceContract:
        if self.equivalence_margin is not None and self.equivalence_margin <= 0:
            raise ValueError("equivalence_margin must be strictly positive when specified.")
        if self.test_family == "equivalence" and self.equivalence_margin is None:
            raise ValueError("test_family='equivalence' requires an explicit equivalence_margin.")
        return self


class ValidityContract(BaseModel):
    """Contract group 5: required checks, allowed exceptions, evidence level, and study status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    required_checks: tuple[str, ...] = ()
    allowed_exceptions: dict[str, str] = Field(default_factory=dict)
    required_evidence_level: EvidenceLevel = EvidenceLevel.L2_METRIC_REPLAY
    study_status: StudyStatus = StudyStatus.EXPLORATORY


class EvaluationContract(BaseModel):
    """Immutable evaluation contract hashed canonically while excluding candidate features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.contract.v1"
    contract_id: str = Field(min_length=1)
    study_id: str = Field(min_length=1)
    population: PopulationContract
    time_and_geography: TimeAndGeographyContract
    decision: DecisionContract
    inference: InferenceContract
    validity: ValidityContract
    candidate_features: dict[str, Any] | None = Field(
        default=None,
        description="Candidate-specific feature metadata excluded from the shared comparison key.",
    )

    def canonical_dict(self, *, include_candidate_features: bool = False) -> dict[str, Any]:
        """Return a JSON-ready dict; candidate_features is excluded from the comparison key."""
        exclude = set() if include_candidate_features else {"candidate_features"}
        return self.model_dump(mode="json", exclude=exclude)

    def canonical_json(self, *, include_candidate_features: bool = False) -> str:
        """Return canonical sorted-key JSON string."""
        return canonical_json_dumps(
            self.canonical_dict(include_candidate_features=include_candidate_features)
        )

    def sha256(self) -> str:
        """Return SHA-256 hex digest of the shared comparison contract (excluding candidate features)."""
        return sha256_canonical(self.canonical_dict(include_candidate_features=False))

    def candidate_features_sha256(self) -> str | None:
        """Return SHA-256 hex digest of candidate_features, or None if unset."""
        if self.candidate_features is None:
            return None
        return sha256_canonical(self.candidate_features)

    def diff(self, other: EvaluationContract) -> dict[str, tuple[Any, Any]]:
        """Return dotted field-level differences across shared contract fields."""
        left = self.canonical_dict(include_candidate_features=False)
        right = other.canonical_dict(include_candidate_features=False)
        diffs: dict[str, tuple[Any, Any]] = {}
        _collect_diffs(left, right, prefix="", out=diffs)
        return diffs

    def assert_comparable(self, other: EvaluationContract) -> None:
        """Refuse comparison if contracts differ, exposing field-level differences."""
        left_digest = self.sha256()
        right_digest = other.sha256()
        if left_digest != right_digest:
            differences = self.diff(other)
            diff_lines = "; ".join(
                f"{field}: {vals[0]!r} != {vals[1]!r}" for field, vals in sorted(differences.items())
            )
            raise ContractMismatchError(
                f"EvaluationContract mismatch ({left_digest[:12]} != {right_digest[:12]}): {diff_lines}",
                differences=differences,
                left_digest=left_digest,
                right_digest=right_digest,
            )


def _collect_diffs(
    left: Any,
    right: Any,
    *,
    prefix: str,
    out: dict[str, tuple[Any, Any]],
) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        all_keys = sorted(set(left.keys()) | set(right.keys()))
        for key in all_keys:
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            if key not in left:
                out[child_prefix] = (None, right[key])
            elif key not in right:
                out[child_prefix] = (left[key], None)
            else:
                _collect_diffs(left[key], right[key], prefix=child_prefix, out=out)
    elif left != right:
        out[prefix or "<root>"] = (left, right)


class CheckResult(BaseModel):
    """Structured result for a single check, requiring a reason for any omission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_id: str = Field(min_length=1)
    family: CheckFamily
    status: CheckStatus
    severity: CheckSeverity = CheckSeverity.REQUIRED
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_reason_for_omission_or_failure(self) -> CheckResult:
        if self.status in (CheckStatus.NOT_RUN, CheckStatus.NOT_APPLICABLE) and not self.reason.strip():
            raise ValueError(
                f"Check '{self.check_id}' with status {self.status.value} must provide a non-empty reason."
            )
        return self


class ApplicabilityEntry(BaseModel):
    """Declares whether a check applies and is required for a given task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_id: str = Field(min_length=1)
    family: CheckFamily
    applicable: bool
    required: bool = True
    reason: str = ""

    @model_validator(mode="after")
    def _validate_entry(self) -> ApplicabilityEntry:
        if not self.applicable:
            if self.required:
                raise ValueError(
                    f"Check '{self.check_id}' cannot be required when applicable=False."
                )
            if not self.reason.strip():
                raise ValueError(
                    f"Non-applicable check '{self.check_id}' must provide an explicit reason."
                )
        return self


class ApplicabilityEvaluation(BaseModel):
    """Outcome of checking a set of CheckResults against an ApplicabilityMatrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: str
    passed: bool
    blocking_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    missing_required: tuple[str, ...] = ()
    failed_required: tuple[str, ...] = ()
    not_run_required: tuple[str, ...] = ()
    not_applicable_checks: tuple[str, ...] = ()


class ApplicabilityMatrix(BaseModel):
    """Versioned task-specific check applicability matrix (Plan v4 Section 4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.applicability.v1"
    task: str = Field(min_length=1)
    entries: tuple[ApplicabilityEntry, ...]

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> ApplicabilityMatrix:
        seen: set[str] = set()
        for entry in self.entries:
            if entry.check_id in seen:
                raise ValueError(f"Duplicate check_id '{entry.check_id}' in ApplicabilityMatrix.")
            seen.add(entry.check_id)
        return self

    def get(self, check_id: str) -> ApplicabilityEntry | None:
        for entry in self.entries:
            if entry.check_id == check_id:
                return entry
        return None

    def required_check_ids(self) -> frozenset[str]:
        return frozenset(e.check_id for e in self.entries if e.applicable and e.required)

    def applicable_check_ids(self) -> frozenset[str]:
        return frozenset(e.check_id for e in self.entries if e.applicable)

    def evaluate(
        self,
        results: Sequence[CheckResult],
        *,
        allowed_exceptions: dict[str, str] | None = None,
    ) -> ApplicabilityEvaluation:
        """Evaluate check results against this matrix; non-applicable checks never block."""
        exceptions = allowed_exceptions or {}
        by_id: dict[str, CheckResult] = {}
        for result in results:
            by_id[result.check_id] = result

        blocking_reasons: list[str] = []
        warnings: list[str] = []
        missing_required: list[str] = []
        failed_required: list[str] = []
        not_run_required: list[str] = []
        not_applicable_checks: list[str] = []

        for entry in self.entries:
            res = by_id.get(entry.check_id)
            if not entry.applicable:
                not_applicable_checks.append(entry.check_id)
                continue

            if res is None:
                if entry.required and entry.check_id not in exceptions:
                    missing_required.append(entry.check_id)
                    blocking_reasons.append(f"Missing required check '{entry.check_id}' ({entry.family.value}).")
                elif entry.check_id in exceptions:
                    warnings.append(
                        f"Check '{entry.check_id}' omitted under allowed exception: {exceptions[entry.check_id]}"
                    )
                continue

            if res.status == CheckStatus.PASS:
                continue

            if res.status == CheckStatus.NOT_APPLICABLE:
                if entry.required and entry.check_id not in exceptions:
                    blocking_reasons.append(
                        f"Required check '{entry.check_id}' was marked NOT_APPLICABLE without exception: {res.reason}"
                    )
                    not_run_required.append(entry.check_id)
                else:
                    not_applicable_checks.append(entry.check_id)
                continue

            if res.status == CheckStatus.NOT_RUN:
                if entry.required and entry.check_id not in exceptions:
                    not_run_required.append(entry.check_id)
                    blocking_reasons.append(
                        f"Required check '{entry.check_id}' was NOT_RUN: {res.reason}"
                    )
                else:
                    warnings.append(f"Optional/exempt check '{entry.check_id}' NOT_RUN: {res.reason}")
                continue

            if res.status == CheckStatus.FAIL:
                if res.severity == CheckSeverity.REQUIRED and entry.required:
                    failed_required.append(entry.check_id)
                    reason_text = res.reason or "failed"
                    blocking_reasons.append(
                        f"Required check '{entry.check_id}' FAILED: {reason_text}"
                    )
                else:
                    warnings.append(
                        f"{res.severity.value} check '{entry.check_id}' failed: {res.reason}"
                    )

        # Also catch any extra REQUIRED FAIL check results not declared in the matrix.
        known_ids = {e.check_id for e in self.entries}
        for result in results:
            if result.check_id not in known_ids and result.status == CheckStatus.FAIL:
                if result.severity == CheckSeverity.REQUIRED:
                    failed_required.append(result.check_id)
                    blocking_reasons.append(
                        f"Additional required check '{result.check_id}' FAILED: {result.reason or 'failed'}"
                    )
                else:
                    warnings.append(
                        f"Additional {result.severity.value} check '{result.check_id}' failed: {result.reason}"
                    )

        return ApplicabilityEvaluation(
            task=self.task,
            passed=len(blocking_reasons) == 0,
            blocking_reasons=tuple(blocking_reasons),
            warnings=tuple(warnings),
            missing_required=tuple(missing_required),
            failed_required=tuple(failed_required),
            not_run_required=tuple(not_run_required),
            not_applicable_checks=tuple(not_applicable_checks),
        )


def default_applicability_matrix(task: str) -> ApplicabilityMatrix:
    """Return a versioned default ApplicabilityMatrix for standard California wildfire tasks."""
    normalized = task.strip().lower()
    if normalized in {"damage_triage", "e1_damage_triage", "e3_transfer", "e4_prefire"}:
        return ApplicabilityMatrix(
            task=normalized,
            entries=(
                ApplicabilityEntry(check_id="g1_inputs_rights_and_schema", family=CheckFamily.G1_INPUTS, applicable=True, required=True),
                ApplicabilityEntry(
                    check_id="g2_physics_rothermel_and_grid",
                    family=CheckFamily.G2_PHYSICS,
                    applicable=False,
                    required=False,
                    reason="Tabular/imagery structure damage task does not execute a physical fire-spread model.",
                ),
                ApplicabilityEntry(check_id="g3_availability_chronology_and_cutoff", family=CheckFamily.G3_AVAILABILITY, applicable=True, required=True),
                ApplicabilityEntry(check_id="g4_leakage_label_perturbation", family=CheckFamily.G4_LEAKAGE, applicable=True, required=False, reason="Applicable when fitted stages are replayed; L2 archived predictions declare omitted stages."),
                ApplicabilityEntry(check_id="g5_comparison_contract_and_alignment", family=CheckFamily.G5_COMPARISON, applicable=True, required=True),
                ApplicabilityEntry(check_id="g6_interpretation_placebos_and_claims", family=CheckFamily.G6_INTERPRETATION, applicable=True, required=True),
            ),
        )
    if normalized in {"dfmc_weather", "e2_dfmc"}:
        return ApplicabilityMatrix(
            task=normalized,
            entries=(
                ApplicabilityEntry(check_id="g1_inputs_sensor_qc_and_rights", family=CheckFamily.G1_INPUTS, applicable=True, required=True),
                ApplicabilityEntry(
                    check_id="g2_physics_spread_symmetry",
                    family=CheckFamily.G2_PHYSICS,
                    applicable=False,
                    required=False,
                    reason="Point-station DFMC forecasting does not run 2D spread grid stencils.",
                ),
                ApplicabilityEntry(check_id="g3_availability_forecast_vs_obs_clock", family=CheckFamily.G3_AVAILABILITY, applicable=True, required=True),
                ApplicabilityEntry(check_id="g4_leakage_split_and_buffer", family=CheckFamily.G4_LEAKAGE, applicable=True, required=True),
                ApplicabilityEntry(check_id="g5_comparison_protocol_and_baseline", family=CheckFamily.G5_COMPARISON, applicable=True, required=True),
                ApplicabilityEntry(check_id="g6_interpretation_whole_day_placebo", family=CheckFamily.G6_INTERPRETATION, applicable=True, required=True),
            ),
        )
    if normalized in {"conformal_tasking", "e5_mosquito"}:
        return ApplicabilityMatrix(
            task=normalized,
            entries=(
                ApplicabilityEntry(check_id="g1_inputs_rights_and_schema", family=CheckFamily.G1_INPUTS, applicable=True, required=True),
                ApplicabilityEntry(
                    check_id="g2_physics_spread_symmetry",
                    family=CheckFamily.G2_PHYSICS,
                    applicable=False,
                    required=False,
                    reason="Conformal triage calibration operates on tabular structure scores rather than physical spread grids.",
                ),
                ApplicabilityEntry(check_id="g3_availability_incident_split", family=CheckFamily.G3_AVAILABILITY, applicable=True, required=True),
                ApplicabilityEntry(check_id="g4_leakage_label_canary", family=CheckFamily.G4_LEAKAGE, applicable=True, required=True),
                ApplicabilityEntry(check_id="g5_comparison_decision_alignment", family=CheckFamily.G5_COMPARISON, applicable=True, required=True),
                ApplicabilityEntry(check_id="g6_interpretation_typed_for_fnr", family=CheckFamily.G6_INTERPRETATION, applicable=True, required=True),
            ),
        )
    if normalized in {"fire_spread_physics", "e6_physics"}:
        return ApplicabilityMatrix(
            task=normalized,
            entries=(
                ApplicabilityEntry(check_id="g1_inputs_units_and_rights", family=CheckFamily.G1_INPUTS, applicable=True, required=True),
                ApplicabilityEntry(check_id="g2_physics_behave_and_rotation", family=CheckFamily.G2_PHYSICS, applicable=True, required=True),
                ApplicabilityEntry(check_id="g3_availability_wind_and_fuel_vintage", family=CheckFamily.G3_AVAILABILITY, applicable=True, required=True),
                ApplicabilityEntry(
                    check_id="g4_leakage_label_canary",
                    family=CheckFamily.G4_LEAKAGE,
                    applicable=False,
                    required=False,
                    reason="Deterministic physical Rothermel benchmark has no learned label-fitting stage.",
                ),
                ApplicabilityEntry(check_id="g5_comparison_controls_and_arm_binding", family=CheckFamily.G5_COMPARISON, applicable=True, required=True),
                ApplicabilityEntry(check_id="g6_interpretation_diagnostic_thresholds", family=CheckFamily.G6_INTERPRETATION, applicable=True, required=True),
            ),
        )
    raise ValueError(f"Unknown task '{task}' for default_applicability_matrix.")
