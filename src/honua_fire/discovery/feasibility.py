"""Pre-experiment feasibility, hindsight oracle ceiling, and coverage diagnostics.

Helps scientists kill unpromising directions *before* training by computing:
1. Finite-menu hindsight oracle ceilings (with fractional tie-split verification,
   paired cluster bootstrap, and optional exact multinomial bootstrap bounds).
2. Sensor outage / missing-coverage audits kept strictly separate from observed zeros.
3. Subgroup and within-fire contrast support, minimum detectable effect (MDE),
   and required independent cluster counts at a prespecified power and alpha.

All outputs carry ``scope='pre_experiment_feasibility_diagnostic'`` and
``promotable=False`` so hindsight ceilings can never be mistaken for field performance.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize, stats

from honua_fire.contracts import sha256_canonical
from honua_fire.metrics.typed_metrics import paired_cluster_mean_ci

FeasibilityVerdict = Literal[
    "FEASIBLE_TO_TEST",
    "CEILING_BELOW_THRESHOLD",
    "UNDERPOWERED_CONTRAST",
    "INSUFFICIENT_SUPPORT",
]


class OracleCeilingResult(BaseModel):
    """Pre-training upper bound for selecting one model per incident from a fixed menu."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope: Literal["pre_experiment_feasibility_diagnostic"] = "pre_experiment_feasibility_diagnostic"
    promotable: Literal[False] = False
    horizon: str = Field(min_length=1)
    menu_arms: tuple[str, ...]
    strongest_fixed_arm: str
    n_incidents: int = Field(ge=1)
    fixed_total: float
    oracle_total: float
    gain_total: float
    gain_per_incident: float
    incidents_helped: int = Field(ge=0)
    ci_low: float
    ci_high: float
    exact_bootstrap_ci_low: float | None = None
    exact_bootstrap_ci_high: float | None = None
    required_lower_bound: float
    alpha: float = Field(gt=0.0, lt=1.0)
    n_bootstrap: int = Field(ge=100)
    seed: int
    verdict: FeasibilityVerdict
    input_digest: str
    rationale: str


class CoverageAuditResult(BaseModel):
    """Distinguishes missing sensor coverage (outage/cloud) from observed zero detections."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope: Literal["pre_experiment_feasibility_diagnostic"] = "pre_experiment_feasibility_diagnostic"
    promotable: Literal[False] = False
    sensor_name: str = Field(min_length=1)
    n_incidents: int = Field(ge=0)
    n_records: int = Field(ge=0)
    missing_coverage_records: int = Field(ge=0)
    observed_zero_records: int = Field(ge=0)
    observed_positive_records: int = Field(ge=0)
    zero_coverage_incidents: int = Field(ge=0)
    zero_detection_covered_incidents: int = Field(ge=0)
    median_usable_share: float | None = None
    min_usable_share: float | None = None
    max_usable_share: float | None = None
    missing_coverage_share: float | None = None
    warnings: tuple[str, ...] = ()


class ContrastFeasibilityResult(BaseModel):
    """Pre-training statistical power and sample-support diagnostic for a paired contrast."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope: Literal["pre_experiment_feasibility_diagnostic"] = "pre_experiment_feasibility_diagnostic"
    promotable: Literal[False] = False
    contrast_name: str = Field(min_length=1)
    n_paired_clusters: int = Field(ge=0)
    min_required_clusters: int = Field(ge=1)
    target_margin: float = Field(gt=0.0)
    paired_sd: float | None = None
    minimum_detectable_effect: float | None = None
    clusters_needed_for_power: int | None = None
    estimated_power_at_margin: float | None = None
    alpha: float = Field(gt=0.0, lt=1.0)
    target_power: float = Field(gt=0.0, lt=1.0)
    inference_method: str = "student_t_noncentral"
    verdict: FeasibilityVerdict
    rationale: str


def compute_fractional_topk_captures(
    scores: Sequence[float] | np.ndarray,
    outcomes: Sequence[int] | np.ndarray,
    *,
    budget_k: int,
) -> float:
    """Compute exact expected captures in top-k under uniform random tie-splitting."""
    if budget_k < 1:
        raise ValueError(f"budget_k must be >= 1, got {budget_k}.")
    s = pd.Series(np.asarray(scores, dtype=float))
    y = np.asarray(outcomes, dtype=float)
    if len(s) != len(y) or len(s) == 0:
        raise ValueError("scores and outcomes must be non-empty 1D arrays of equal length.")
    if not np.isfinite(s.to_numpy()).all():
        raise ValueError("scores must be finite.")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("outcomes must be binary (0 or 1).")
    k = min(int(budget_k), len(s))
    rank = s.rank(method="min", ascending=False)
    tie_count = s.groupby(s).transform("size")
    weights = ((k + 1 - rank) / tie_count).clip(lower=0.0, upper=1.0).to_numpy(dtype=float)
    return float(weights @ y)


def aggregate_topk_table_from_rows(
    rows: pd.DataFrame,
    *,
    incident_col: str,
    outcome_col: str,
    arm_cols: Sequence[str],
    budget_k: int = 100,
) -> pd.DataFrame:
    """Build an incident-by-arm fractional top-k capture table from structure-level rows."""
    required = {incident_col, outcome_col, *arm_cols}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Missing required columns for top-k aggregation: {missing}")
    records: list[dict[str, object]] = []
    for inc_id, grp in rows.groupby(incident_col, sort=True):
        row_out: dict[str, object] = {"incident": str(inc_id)}
        y = grp[outcome_col].to_numpy(dtype=float)
        for arm in arm_cols:
            row_out[arm] = compute_fractional_topk_captures(
                grp[arm].to_numpy(dtype=float), y, budget_k=budget_k
            )
        records.append(row_out)
    return pd.DataFrame(records).set_index("incident")


def _resolve_scaled_ints(arr: np.ndarray, scale: int | None) -> tuple[list[int], int]:
    """Scale finite 1D diffs into exact Python integers using an explicit or auto-selected denominator."""
    if scale is None:
        fracs: list[Fraction] = []
        for raw_v in arr:
            val = float(raw_v)
            frac = Fraction(val).limit_denominator(10_000)
            if abs(float(frac) - val) > 1e-9:
                raise ValueError(
                    "exact_multinomial_bootstrap_bounds could not find an exact rational scale "
                    "(denominator <= 10000) within 1e-9."
                )
            fracs.append(frac)
        resolved_scale = math.lcm(*(f.denominator for f in fracs))
        return [int(f * resolved_scale) for f in fracs], resolved_scale

    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}.")
    resolved_scale = int(scale)
    scaled_ints = [int(round(float(v) * resolved_scale)) for v in arr]
    for s_val, raw_v in zip(scaled_ints, arr, strict=True):
        if abs(s_val / resolved_scale - float(raw_v)) > 1e-9:
            raise ValueError(
                f"exact_multinomial_bootstrap_bounds requires values representable at 1/{resolved_scale}."
            )
    return scaled_ints, resolved_scale


def _exact_inv_cdf(items: Sequence[tuple[int, int]], total: int, target: Fraction) -> int:
    """Return the smallest sum whose exact rational CDF Fraction(acc, total) >= target."""
    acc = 0
    rhs = target.numerator * total
    den = target.denominator
    for s_val, cnt in items:
        acc += cnt
        if acc * den >= rhs:
            return s_val
    return items[-1][0]


def exact_multinomial_bootstrap_bounds(
    diffs: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    scale: int | None = 1000,
) -> tuple[float, float]:
    """Compute exact bootstrap percentile CI over all n^n resamples for discrete diffs.

    Uses exact arbitrary-precision Python integer DP over the empirical mass function
    and exact ``Fraction(acc, n**n)`` CDF inversion against ``Fraction(alpha) / 2`` and
    ``1 - Fraction(alpha) / 2`` so dyadic and non-dyadic near-ties never suffer float drift.
    Pass ``scale=None`` to auto-select the smallest exact rational denominator (<= 10000).
    """
    arr = np.asarray(diffs, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("diffs must be a non-empty 1D array.")
    if not np.isfinite(arr).all():
        raise ValueError("diffs must contain only finite values.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")

    scaled_ints, resolved_scale = _resolve_scaled_ints(arr, scale)
    n = len(scaled_ints)
    pmf: Counter[int] = Counter(scaled_ints)
    dist: Counter[int] = Counter({0: 1})
    for _ in range(n):
        nxt: Counter[int] = Counter()
        for total_sum, cnt in dist.items():
            for val, mult in pmf.items():
                nxt[total_sum + val] += cnt * mult
        dist = nxt

    items = sorted(dist.items())
    total_outcomes = n**n
    p_lo = Fraction(alpha) / 2
    p_hi = 1 - p_lo
    lo_sum = _exact_inv_cdf(items, total_outcomes, p_lo)
    hi_sum = _exact_inv_cdf(items, total_outcomes, p_hi)
    denom = n * resolved_scale
    return float(Fraction(lo_sum, denom)), float(Fraction(hi_sum, denom))


def _select_ceiling_verdict(
    *,
    n_incidents: int,
    min_incidents: int,
    ci_low: float,
    required_lower_bound: float,
    exact_low: float | None,
) -> tuple[FeasibilityVerdict, str]:
    if n_incidents < min_incidents:
        return (
            "INSUFFICIENT_SUPPORT",
            f"Only {n_incidents} incidents available (< minimum {min_incidents}); "
            "cannot evaluate oracle feasibility reliably.",
        )
    effective_low = ci_low if exact_low is None else min(ci_low, exact_low)
    boundary = math.nextafter(required_lower_bound, math.inf) if required_lower_bound else 0.0
    if effective_low <= boundary:
        return (
            "CEILING_BELOW_THRESHOLD",
            f"Even a clairvoyant per-incident oracle selector achieves lower bound "
            f"{effective_low:+.4f} <= required {required_lower_bound:+.4f}. "
            "Stop pursuing whole-queue switching across this fixed menu.",
        )
    return (
        "FEASIBLE_TO_TEST",
        f"Hindsight oracle lower bound ({effective_low:+.4f}) clears required threshold "
        f"({required_lower_bound:+.4f}); further selector research is not ruled out.",
    )


def evaluate_oracle_ceiling(
    per_incident_scores: pd.DataFrame,
    *,
    horizon: str,
    menu_arms: Sequence[str],
    required_lower_bound: float = 1.0,
    fixed_baseline_arm: str | None = None,
    alpha: float = 0.05,
    n_bootstrap: int = 10_000,
    seed: int = 20261214,
    min_incidents: int = 5,
    compute_exact_bootstrap: bool = False,
    exact_scale: int | None = 1000,
) -> OracleCeilingResult:
    """Compute hindsight oracle upper bound over a finite model menu before training."""
    arms = tuple(menu_arms)
    if len(arms) < 2:
        raise ValueError("menu_arms must include at least two candidate arms.")
    missing = [arm for arm in arms if arm not in per_incident_scores.columns]
    if missing:
        raise ValueError(f"Missing menu arm columns: {missing}")
    if len(per_incident_scores) == 0:
        raise ValueError("per_incident_scores must contain at least one incident.")
    table = per_incident_scores.loc[:, list(arms)].astype(float)
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("per_incident_scores contains non-finite values.")

    totals = table.sum(axis=0)
    strongest_arm = fixed_baseline_arm or str(totals.idxmax())
    if strongest_arm not in arms:
        raise ValueError(f"fixed_baseline_arm={strongest_arm!r} must be in menu_arms.")

    base = table[strongest_arm].to_numpy(dtype=float)
    oracle = table.max(axis=1).to_numpy(dtype=float)
    diffs = oracle - base
    ci = paired_cluster_mean_ci(
        diffs, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha, method="percentile"
    )
    ci_low, ci_high = ci.ci_low, ci.ci_high
    exact_lo, exact_hi = (
        exact_multinomial_bootstrap_bounds(diffs, alpha=alpha, scale=exact_scale)
        if compute_exact_bootstrap
        else (None, None)
    )
    verdict, rationale = _select_ceiling_verdict(
        n_incidents=len(table),
        min_incidents=min_incidents,
        ci_low=ci_low,
        required_lower_bound=required_lower_bound,
        exact_low=exact_lo,
    )
    digest_payload = {
        "incidents": [str(idx) for idx in table.index],
        "arms": list(arms),
        "values": [[round(float(v), 9) for v in row] for row in table.to_numpy()],
    }
    return OracleCeilingResult(
        horizon=horizon,
        menu_arms=arms,
        strongest_fixed_arm=strongest_arm,
        n_incidents=len(table),
        fixed_total=float(base.sum()),
        oracle_total=float(oracle.sum()),
        gain_total=float(diffs.sum()),
        gain_per_incident=float(diffs.mean()),
        incidents_helped=int(np.sum(diffs > 1e-9)),
        ci_low=ci_low,
        ci_high=ci_high,
        exact_bootstrap_ci_low=exact_lo,
        exact_bootstrap_ci_high=exact_hi,
        required_lower_bound=float(required_lower_bound),
        alpha=float(alpha),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        verdict=verdict,
        input_digest=sha256_canonical(digest_payload),
        rationale=rationale,
    )


def audit_coverage_and_zeros(
    rows: pd.DataFrame,
    *,
    sensor_name: str,
    incident_col: str,
    has_coverage_col: str,
    value_col: str,
) -> CoverageAuditResult:
    """Audit missing sensor coverage separately from valid observed zero detections."""
    required = {incident_col, has_coverage_col, value_col}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Missing required columns for coverage audit: {missing}")
    if len(rows) == 0:
        return CoverageAuditResult(
            sensor_name=sensor_name,
            n_incidents=0,
            n_records=0,
            missing_coverage_records=0,
            observed_zero_records=0,
            observed_positive_records=0,
            zero_coverage_incidents=0,
            zero_detection_covered_incidents=0,
            warnings=("Empty input table.",),
        )

    covered = rows[has_coverage_col].astype(bool).to_numpy()
    vals = pd.to_numeric(rows[value_col], errors="coerce").to_numpy(dtype=float)
    valid_covered = covered & np.isfinite(vals)
    missing_cov = ~valid_covered
    obs_zero = valid_covered & (vals == 0.0)
    obs_pos = valid_covered & (vals > 0.0)

    usable_shares: list[float] = []
    zero_cov_inc = 0
    zero_det_cov_inc = 0
    for _, grp_idx in rows.groupby(incident_col, sort=True).groups.items():
        pos = rows.index.get_indexer(grp_idx)
        share = float(np.mean(valid_covered[pos]))
        usable_shares.append(share)
        if share == 0.0:
            zero_cov_inc += 1
        elif not np.any(obs_pos[pos]):
            zero_det_cov_inc += 1

    warnings: list[str] = []
    median_share = float(np.median(usable_shares))
    if zero_cov_inc > 0:
        warnings.append(
            f"{zero_cov_inc}/{len(usable_shares)} incidents have zero usable "
            f"{sensor_name} coverage; encode outages separately from observed zeros."
        )
    if median_share < 0.25:
        warnings.append(
            f"Median usable {sensor_name} share is only {median_share:.1%}; "
            "early decisions will be dominated by fallback behavior."
        )

    return CoverageAuditResult(
        sensor_name=sensor_name,
        n_incidents=len(usable_shares),
        n_records=len(rows),
        missing_coverage_records=int(np.sum(missing_cov)),
        observed_zero_records=int(np.sum(obs_zero)),
        observed_positive_records=int(np.sum(obs_pos)),
        zero_coverage_incidents=zero_cov_inc,
        zero_detection_covered_incidents=zero_det_cov_inc,
        median_usable_share=median_share,
        min_usable_share=float(np.min(usable_shares)),
        max_usable_share=float(np.max(usable_shares)),
        missing_coverage_share=float(np.mean(missing_cov)),
        warnings=tuple(warnings),
    )


def _nct_two_sided_tail(t_crit: float, df: int, ncp: float) -> float:
    """Numerically stable two-sided rejection probability P(|T(df, ncp)| > t_crit)."""
    upper = float(stats.nct.sf(t_crit, df=df, nc=ncp))
    # By symmetry P(T(df, ncp) <= -t_crit) = P(T(df, -ncp) >= t_crit); avoids scipy nct.cdf NaNs.
    lower = float(stats.nct.sf(t_crit, df=df, nc=-ncp)) if ncp < 10.0 else 0.0
    if not math.isfinite(lower):
        lower = 0.0
    if not math.isfinite(upper):
        upper = 1.0 if ncp > t_crit else 0.0
    return min(1.0, max(0.0, upper + lower))


def _student_t_two_sided_power(
    n_clusters: int,
    effect: float,
    paired_sd: float,
    alpha: float,
) -> float:
    """Exact two-sided paired Student-t power via noncentral-t (df = n - 1)."""
    df = n_clusters - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    ncp = effect * math.sqrt(n_clusters) / paired_sd
    return _nct_two_sided_tail(t_crit, df, ncp)


def _student_t_mde(
    n_clusters: int,
    paired_sd: float,
    alpha: float,
    target_power: float,
) -> float:
    """Exact minimum detectable effect for two-sided paired Student-t test (df = n - 1)."""
    if target_power <= alpha:
        return 0.0
    df = n_clusters - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))

    def _power_gap(ncp: float) -> float:
        return _nct_two_sided_tail(t_crit, df, ncp) - target_power

    hi = max(1.0, t_crit + float(stats.norm.ppf(target_power)) + 2.0)
    while _power_gap(hi) < 0.0:
        hi *= 2.0
    ncp_star = float(optimize.brentq(_power_gap, 0.0, hi, xtol=1e-10, rtol=1e-10))
    return float(ncp_star * paired_sd / math.sqrt(n_clusters))


def _student_t_clusters_needed(
    target_margin: float,
    paired_sd: float,
    alpha: float,
    target_power: float,
) -> int:
    """Smallest integer n >= 2 achieving target_power under exact noncentral-t."""
    if _student_t_two_sided_power(2, target_margin, paired_sd, alpha) >= target_power:
        return 2
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(target_power))
    n_init = max(4, int(math.ceil(((z_alpha + z_beta) * paired_sd / target_margin) ** 2)) + 2)
    lo = 2
    hi = n_init
    while _student_t_two_sided_power(hi, target_margin, paired_sd, alpha) < target_power:
        lo = hi
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _student_t_two_sided_power(mid, target_margin, paired_sd, alpha) >= target_power:
            hi = mid
        else:
            lo = mid
    return hi


def evaluate_contrast_feasibility(
    *,
    contrast_name: str,
    n_paired_clusters: int,
    target_margin: float,
    paired_sd: float | None = None,
    pilot_diffs: Sequence[float] | None = None,
    min_required_clusters: int = 5,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> ContrastFeasibilityResult:
    """Assess whether a planned paired cluster contrast has enough support and power."""
    if target_margin <= 0.0 or not math.isfinite(target_margin):
        raise ValueError(f"target_margin must be finite and > 0, got {target_margin!r}.")
    sd = paired_sd
    if sd is None and pilot_diffs is not None:
        arr = np.asarray(pilot_diffs, dtype=float)
        if len(arr) >= 2 and np.isfinite(arr).all():
            sd = float(np.std(arr, ddof=1))

    if n_paired_clusters < min_required_clusters:
        return ContrastFeasibilityResult(
            contrast_name=contrast_name,
            n_paired_clusters=n_paired_clusters,
            min_required_clusters=min_required_clusters,
            target_margin=target_margin,
            paired_sd=sd,
            alpha=alpha,
            target_power=target_power,
            verdict="INSUFFICIENT_SUPPORT",
            rationale=(
                f"Only {n_paired_clusters} paired clusters available "
                f"(< minimum {min_required_clusters}); skip confirmatory inference."
            ),
        )

    if sd is None or sd <= 0.0 or not math.isfinite(sd):
        return ContrastFeasibilityResult(
            contrast_name=contrast_name,
            n_paired_clusters=n_paired_clusters,
            min_required_clusters=min_required_clusters,
            target_margin=target_margin,
            paired_sd=sd,
            alpha=alpha,
            target_power=target_power,
            verdict="FEASIBLE_TO_TEST",
            rationale=(
                f"{n_paired_clusters} paired clusters clear minimum support ({min_required_clusters}); "
                "no positive pilot SD supplied to bound MDE."
            ),
        )

    if n_paired_clusters < 2:
        return ContrastFeasibilityResult(
            contrast_name=contrast_name,
            n_paired_clusters=n_paired_clusters,
            min_required_clusters=min_required_clusters,
            target_margin=target_margin,
            paired_sd=sd,
            alpha=alpha,
            target_power=target_power,
            verdict="INSUFFICIENT_SUPPORT",
            rationale=(
                f"Only {n_paired_clusters} paired cluster(s) available; "
                "paired Student-t power and MDE require at least 2 paired clusters."
            ),
        )

    mde = _student_t_mde(n_paired_clusters, sd, alpha, target_power)
    n_needed = _student_t_clusters_needed(target_margin, sd, alpha, target_power)
    est_power = _student_t_two_sided_power(n_paired_clusters, target_margin, sd, alpha)

    if mde > target_margin:
        return ContrastFeasibilityResult(
            contrast_name=contrast_name,
            n_paired_clusters=n_paired_clusters,
            min_required_clusters=min_required_clusters,
            target_margin=target_margin,
            paired_sd=sd,
            minimum_detectable_effect=mde,
            clusters_needed_for_power=n_needed,
            estimated_power_at_margin=est_power,
            alpha=alpha,
            target_power=target_power,
            verdict="UNDERPOWERED_CONTRAST",
            rationale=(
                f"Student-t MDE ({mde:.4f}, df={n_paired_clusters - 1}) exceeds target margin "
                f"({target_margin:.4f}); exact power is {est_power:.1%} with {n_paired_clusters} "
                f"clusters (need {n_needed} clusters for {target_power:.0%} power)."
            ),
        )
    return ContrastFeasibilityResult(
        contrast_name=contrast_name,
        n_paired_clusters=n_paired_clusters,
        min_required_clusters=min_required_clusters,
        target_margin=target_margin,
        paired_sd=sd,
        minimum_detectable_effect=mde,
        clusters_needed_for_power=n_needed,
        estimated_power_at_margin=est_power,
        alpha=alpha,
        target_power=target_power,
        verdict="FEASIBLE_TO_TEST",
        rationale=(
            f"Student-t MDE ({mde:.4f}, df={n_paired_clusters - 1}) <= target margin "
            f"({target_margin:.4f}); exact power is {est_power:.1%} with {n_paired_clusters} clusters."
        ),
    )


def summarize_subgroup_support(
    zone_counts: Mapping[str, Mapping[str, int]],
    *,
    min_sites_per_event: int = 100,
    min_blocks: int = 5,
) -> dict[str, dict[str, object]]:
    """Summarize within-fire zone overlap support before running subgroup comparisons."""
    summary: dict[str, dict[str, object]] = {}
    for contrast_label, counts in sorted(zone_counts.items()):
        shared_events = int(counts.get("shared_events", 0))
        shared_blocks = int(counts.get("shared_blocks", 0))
        eligible = shared_blocks >= min_blocks and shared_events >= min_blocks
        summary[contrast_label] = {
            "shared_events": shared_events,
            "shared_blocks": shared_blocks,
            "min_sites_per_event": min_sites_per_event,
            "min_blocks": min_blocks,
            "verdict": "FEASIBLE_TO_TEST" if eligible else "INSUFFICIENT_SUPPORT",
        }
    return summary
