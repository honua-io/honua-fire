"""Verdict rule and claim record builder (rule R6)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from honua_fire.contract import Contract, Metric, Rule, Shape, Status, TimingMode
from honua_fire.priorwork import prior_sentences
from honua_fire.stats import Comparison

__all__ = [
    "CLAIM_SCHEMA",
    "REQUIRED_CHECKS",
    "Verdict",
    "CheckStatus",
    "Stamp",
    "CheckResult",
    "Exposure",
    "Claim",
    "decide",
    "build_claim",
    "format_number",
]

CLAIM_SCHEMA: Literal["honua.fire.claim.v3"] = "honua.fire.claim.v3"
REQUIRED_CHECKS = (
    "fit.model",
    "fit.licence",
    "time.asof",
    "time.per_unit",
    "split.clusters_disjoint",
    "split.label_canary",
    "inputs.present",
    "population.complete",
    "design.error_rate",
    "ledger.recorded",
)
_REFUSED = frozenset({"INVALID_EVALUATION", "FORECAST_NO_TRUTH", "INSUFFICIENT_EVIDENCE"})
_STAMP_LIMITS = {
    "EXPLORATORY": "EXPLORATORY: does not establish confirmatory evidence.",
    "SYNTHETIC": "SYNTHETIC: demonstration on synthetic data does not show real-world skill.",
    "HINDCAST": "HINDCAST: retrospective skill does not show operational forecast timing.",
    "IN_SAMPLE": "IN_SAMPLE: evaluation overlaps training data, not out-of-sample skill.",
    "NO_LEAK_TEST": "NO_LEAK_TEST: label canary was exempted so leakage was not tested.",
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)


class Verdict(StrEnum):
    INVALID_EVALUATION = "INVALID_EVALUATION"
    FORECAST_NO_TRUTH = "FORECAST_NO_TRUTH"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    PRACTICALLY_EQUIVALENT = "PRACTICALLY_EQUIVALENT"
    SUPERIOR = "SUPERIOR"
    INFERIOR = "INFERIOR"
    INCONCLUSIVE = "INCONCLUSIVE"


class CheckStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class Stamp(StrEnum):
    EXPLORATORY = "EXPLORATORY"
    CONFIRMATORY = "CONFIRMATORY"
    SYNTHETIC = "SYNTHETIC"
    HINDCAST = "HINDCAST"
    IN_SAMPLE = "IN_SAMPLE"
    NO_LEAK_TEST = "NO_LEAK_TEST"


class CheckResult(_StrictModel):
    check: str
    status: CheckStatus
    reason: str = ""
    stamp: Stamp | None = None

    @model_validator(mode="after")
    def _validate(self) -> CheckResult:
        if self.check not in REQUIRED_CHECKS:
            raise ValueError(f"unknown check: {self.check!r}")
        if self.status != CheckStatus.PASS and not self.reason.strip():
            raise ValueError(f"non-PASS check {self.check!r} must include a reason")
        return self


class Exposure(_StrictModel):
    declared_before_look: bool
    clusters_seen_before: tuple[str, ...] = ()


class Claim(_StrictModel):
    schema_version: Literal["honua.fire.claim.v3"]
    contract_digest: str
    contract_id: str
    study_id: str
    question: str
    run_id: str
    verdict: Verdict
    stamps: tuple[Stamp, ...]
    reasons: tuple[str, ...]
    candidate: str
    baseline: str
    metric: Metric
    units: str
    rule: Rule
    bar: float
    level: float
    null_shape: Shape
    effect: float | None
    interval_low: float | None
    interval_high: float | None
    n_clusters: int | None
    min_clusters: int
    wins: int | None
    losses: int | None
    ties: int | None
    worst_cluster: str | None
    worst_difference: float | None
    leave_one_out_low: float | None
    leave_one_out_high: float | None
    sign_flip_p: float | None
    sign_flip_exact: bool | None
    undefined_clusters: tuple[str, ...]
    checks: tuple[CheckResult, ...]
    wording: str
    does_not_show: tuple[str, ...]

    @field_validator("checks")
    @classmethod
    def _order_checks(cls, value: tuple[CheckResult, ...]) -> tuple[CheckResult, ...]:
        return tuple(sorted(value, key=lambda item: REQUIRED_CHECKS.index(item.check)))


def format_number(value: float) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("value must be a finite real number")
    return f"{float(value):+.4g}"


def _validate_inputs(
    contract: Contract,
    checks: Sequence[CheckResult],
    comparison: Comparison | None,
    truth_available: bool,
) -> dict[str, CheckResult]:
    if not isinstance(truth_available, bool):
        raise ValueError("truth_available must be a boolean")
    by_name: dict[str, CheckResult] = {}
    for item in checks:
        if not isinstance(item, CheckResult) or item.check in by_name:
            raise ValueError(f"invalid or duplicate check result: {item!r}")
        by_name[item.check] = item
    if truth_available and comparison is None:
        raise ValueError("comparison is required when truth_available is True")
    if not truth_available and (
        comparison is not None or contract.timing.mode == TimingMode.HINDCAST
    ):
        raise ValueError("truth_available=False requires forecast mode and comparison=None")
    if comparison is not None and comparison.contract_digest != contract.digest():
        raise ValueError("comparison contract_digest does not match contract digest")
    return by_name


def _gaps(contract: Contract, by_name: dict[str, CheckResult], comp: Comparison) -> list[str]:
    exempt = {ex.check for ex in contract.exempt}
    gaps: list[str] = []
    for name in REQUIRED_CHECKS:
        if name in exempt:
            continue
        res = by_name.get(name)
        if res is None:
            gaps.append(f"Required check {name} is absent.")
        elif res.status == CheckStatus.NOT_RUN:
            gaps.append(f"Required check {name} was not run: {res.reason}")
    if comp.n_clusters < (req := contract.inference.min_clusters):
        gaps.append(f"Only {comp.n_clusters} defined clusters; minimum required is {req}.")
    n_undef = len(comp.undefined_clusters)
    if n_undef > (allowed := contract.inference.undefined_clusters_allowed):
        gaps.append(f"{n_undef} undefined clusters exceed allowed {allowed}.")
    if comp.interval is None or comp.effect is None:
        gaps.append("No deciding interval is available.")
    elif comp.interval.high - comp.interval.low <= 1e-9 * max(1.0, abs(comp.effect)):
        gaps.append("Deciding interval has no width; spread was not observed across clusters.")
    return gaps


def decide(
    contract: Contract,
    checks: Sequence[CheckResult],
    comparison: Comparison | None,
    *,
    truth_available: bool = True,
) -> tuple[Verdict, tuple[str, ...]]:
    by_name = _validate_inputs(contract, checks, comparison, truth_available)
    failed = [
        f"Check {name} failed: {by_name[name].reason}"
        for name in REQUIRED_CHECKS
        if name in by_name and by_name[name].status == CheckStatus.FAIL
    ]
    if failed:
        return Verdict.INVALID_EVALUATION, tuple(failed)
    if not truth_available:
        return Verdict.FORECAST_NO_TRUTH, ("Truth has not yet been observed for this forecast.",)
    assert comparison is not None
    if gaps := _gaps(contract, by_name, comparison):
        return Verdict.INSUFFICIENT_EVIDENCE, tuple(gaps)
    assert comparison.interval is not None
    low, high, bar = comparison.interval.low, comparison.interval.high, contract.bar
    if contract.decision.rule == Rule.EQUIVALENCE and (-bar < low) and (high < bar):
        msg = f"Interval lies wholly inside ({format_number(-bar)}, {format_number(bar)})."
        return Verdict.PRACTICALLY_EQUIVALENT, (msg,)
    if low > bar:
        return Verdict.SUPERIOR, (f"Interval lower end exceeds bar ({format_number(bar)}).",)
    if high < -bar:
        msg = f"Interval upper end is below negative bar ({format_number(-bar)})."
        return Verdict.INFERIOR, (msg,)
    return Verdict.INCONCLUSIVE, ("Interval does not settle the decision rule.",)


def _stamps_and_reasons(
    contract: Contract,
    checks: Sequence[CheckResult],
    comparison: Comparison | None,
    exposure: Exposure,
    *,
    synthetic: bool = False,
) -> tuple[tuple[Stamp, ...], tuple[str, ...]]:
    exp: list[str] = []
    if contract.status != Status.CONFIRMATORY:
        exp.append("Contract requested exploratory status.")
    if not exposure.declared_before_look:
        exp.append("Contract was not declared before the look.")
    if exposure.clusters_seen_before:
        seen = ", ".join(sorted(set(exposure.clusters_seen_before)))
        exp.append(f"Clusters were seen in prior ledger entries: {seen}.")
    if contract.exempt:
        desc = "; ".join(f"{item.check} ({item.reason})" for item in contract.exempt)
        exp.append(f"Contract exempts checks: {desc}.")
    stamps: list[Stamp] = [Stamp.EXPLORATORY if exp else Stamp.CONFIRMATORY]
    is_syn = contract.synthetic or (comparison is not None and comparison.synthetic) or synthetic
    flags = (
        (is_syn, Stamp.SYNTHETIC),
        (contract.timing.mode == TimingMode.HINDCAST, Stamp.HINDCAST),
        (any(item.stamp == Stamp.IN_SAMPLE for item in checks), Stamp.IN_SAMPLE),
        (any(item.check == "split.label_canary" for item in contract.exempt), Stamp.NO_LEAK_TEST),
    )
    stamps.extend(stamp for active, stamp in flags if active)
    return tuple(stamps), tuple(exp)


def _does_not_show(stamps: tuple[Stamp, ...], null_shape: Shape) -> tuple[str, ...]:
    base = (
        "Does not cover untested cluster types or detect looks taken outside the ledger.",
        f"The assumed shape of cluster differences: {null_shape.value} "
        "is the owner's assumption and was not tested.",
    )
    return base + tuple(_STAMP_LIMITS[s.value] for s in stamps if s.value in _STAMP_LIMITS)


def _render_wording(
    verdict: Verdict,
    stamps: tuple[Stamp, ...],
    reasons: tuple[str, ...],
    contract: Contract,
    digest: str,
    run_id: str,
    quoted: tuple[float, float, float, int] | None,
) -> str:
    head = (
        f"{verdict.value}: {contract.arms.candidate} vs {contract.arms.baseline} "
        f"on {contract.metric.name.value} ({contract.metric.units})"
    )
    if quoted is not None:
        effect, low, high, n_clusters = quoted
        pct = f"{100.0 * contract.level:.4g}%"
        shape = contract.inference.null_shape.value
        parts = [
            f"{head}: effect {format_number(effect)}, "
            f"{pct} interval [{format_number(low)}, {format_number(high)}] "
            f"across {n_clusters} clusters "
            f"(assumed shape of cluster differences: {shape})."
        ]
        if verdict == Verdict.INCONCLUSIVE:
            parts.append("This does not show that the two are equivalent.")
    else:
        parts = [f"{head}; no numeric result reported."]
    if Stamp.SYNTHETIC in stamps:
        parts.append("This is a demonstration on synthetic data.")
    parts.append(f"Stamps: {', '.join(s.value for s in stamps)}.")
    if reasons:
        parts.append(f"Reasons: {' '.join(reasons)}")
    parts.append(f"[contract {digest[:12]} | run {run_id}]")
    return " ".join(parts)


def build_claim(
    contract: Contract,
    checks: Sequence[CheckResult],
    comparison: Comparison | None,
    exposure: Exposure,
    *,
    run_id: str,
    truth_available: bool = True,
    synthetic: bool = False,
) -> Claim:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must not be empty")
    if not isinstance(synthetic, bool):
        raise ValueError("synthetic must be a boolean")
    verdict, verdict_reasons = decide(contract, checks, comparison, truth_available=truth_available)
    stamps, exp_reasons = _stamps_and_reasons(
        contract, checks, comparison, exposure, synthetic=synthetic
    )
    reasons = verdict_reasons + exp_reasons
    digest = contract.digest()
    n_clusters = comparison.n_clusters if comparison is not None else None
    undefined = comparison.undefined_clusters if comparison is not None else ()
    if verdict.value in _REFUSED:
        quoted: tuple[float, float, float, int] | None = None
        effect = low = high = worst_diff = loo_low = loo_high = sf_p = None
        wins = losses = ties = worst_cluster = sf_exact = None
    else:
        assert comparison is not None and comparison.interval is not None
        assert comparison.effect is not None
        effect, low, high = comparison.effect, comparison.interval.low, comparison.interval.high
        quoted = (effect, low, high, comparison.n_clusters)
        wins, losses, ties = comparison.wins, comparison.losses, comparison.ties
        worst_cluster, worst_diff = comparison.worst_cluster, comparison.worst_difference
        loo_low, loo_high = comparison.leave_one_out_low, comparison.leave_one_out_high
        sf_p, sf_exact = comparison.sign_flip_p, comparison.sign_flip_exact
    prior_wording, prior_limits = prior_sentences(contract.prior_work)
    wording = _render_wording(verdict, stamps, reasons, contract, digest, run_id, quoted)
    if prior_wording:
        wording = f"{wording} {prior_wording}"
    return Claim(
        schema_version=CLAIM_SCHEMA,
        contract_digest=digest,
        contract_id=contract.contract_id,
        study_id=contract.study_id,
        question=contract.question,
        run_id=run_id,
        verdict=verdict,
        stamps=stamps,
        reasons=reasons,
        candidate=contract.arms.candidate,
        baseline=contract.arms.baseline,
        metric=contract.metric.name,
        units=contract.metric.units,
        rule=contract.decision.rule,
        bar=contract.bar,
        level=contract.level,
        null_shape=contract.inference.null_shape,
        effect=effect,
        interval_low=low,
        interval_high=high,
        n_clusters=n_clusters,
        min_clusters=contract.inference.min_clusters,
        wins=wins,
        losses=losses,
        ties=ties,
        worst_cluster=worst_cluster,
        worst_difference=worst_diff,
        leave_one_out_low=loo_low,
        leave_one_out_high=loo_high,
        sign_flip_p=sf_p,
        sign_flip_exact=sf_exact,
        undefined_clusters=undefined,
        checks=tuple(checks),
        wording=wording,
        does_not_show=_does_not_show(stamps, contract.inference.null_shape) + prior_limits,
    )
