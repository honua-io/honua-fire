"""Strongly typed biostatistics, paired cluster bootstrap, and statistical decision rules.

Implements Plan v4 Section 3 (E5 typed FOR vs FNR metrics) and Section 4
(paired cluster inference and ordered statistical decision rules):
- Separates FOR = FN / (FN + TN) (among auto-cleared structures) from
  FNR = FN / (FN + TP) (among destroyed structures), carrying explicit
  numerators, denominators, labels, and metric kinds.
- Undefined rates (denominator == 0) are represented as None, NEVER 0.0.
- Fixed-seed paired cluster bootstrap recomputes pooled nonlinear metrics
  inside each cluster resample and reports Kish effective sample size,
  wins/losses/ties, and raw per-cluster paired outcomes.
- Exact ordered statistical decision rules emit ClaimState while retaining
  all blocking reasons and never inferring equivalence from overlapping
  intervals or zero-crossing confidence intervals.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

from honua_fire.contracts import CheckStatus, ClaimState

BootstrapMethod = Literal["percentile", "bca", "studentized"]

MetricKind = Literal[
    "FOR",
    "FNR",
    "FPR",
    "PRECISION",
    "RECALL",
    "COVERAGE",
    "ABSTENTION_RATE",
    "CUSTOM",
]

DecisionRuleMode = Literal["directional", "equivalence"]


class TypedRate(BaseModel):
    """A strongly typed proportion with explicit numerator, denominator, and semantic role.

    When ``denominator == 0``, ``value`` MUST be ``None`` (never ``0.0``).
    """

    model_config = ConfigDict(frozen=True)

    name: str
    kind: MetricKind
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    numerator_label: str
    denominator_label: str
    value: float | None

    @model_validator(mode="after")
    def _validate_rate_invariants(self) -> TypedRate:
        if self.denominator == 0:
            if self.value is not None:
                raise ValueError(
                    f"TypedRate '{self.name}' ({self.kind}) has denominator=0; "
                    f"value must be None, got {self.value!r}."
                )
            if self.numerator != 0:
                raise ValueError(
                    f"TypedRate '{self.name}' ({self.kind}) cannot have "
                    f"numerator={self.numerator} when denominator=0."
                )
        else:
            if self.numerator > self.denominator:
                raise ValueError(
                    f"TypedRate '{self.name}' ({self.kind}) has numerator "
                    f"{self.numerator} > denominator {self.denominator}."
                )
            expected = self.numerator / self.denominator
            if self.value is None or not np.isfinite(self.value):
                raise ValueError(
                    f"TypedRate '{self.name}' ({self.kind}) with positive denominator "
                    "must have a finite float value."
                )
            if abs(self.value - expected) > 1e-12:
                raise ValueError(
                    f"TypedRate '{self.name}' ({self.kind}) value={self.value} does not "
                    f"match numerator/denominator={expected}."
                )
        return self


def make_typed_rate(
    name: str,
    kind: MetricKind,
    numerator: int,
    denominator: int,
    numerator_label: str,
    denominator_label: str,
) -> TypedRate:
    """Construct a TypedRate with ``value=None`` whenever ``denominator == 0``."""
    num = int(numerator)
    den = int(denominator)
    val = None if den == 0 else float(num / den)
    return TypedRate(
        name=name,
        kind=kind,
        numerator=num,
        denominator=den,
        numerator_label=numerator_label,
        denominator_label=denominator_label,
        value=val,
    )


def assert_metric_kind(rate: TypedRate, expected_kind: MetricKind) -> TypedRate:
    """Guard against silent FOR/FNR or role swaps at call boundaries."""
    if rate.kind != expected_kind:
        raise ValueError(
            f"Metric kind mismatch: expected {expected_kind!r}, got {rate.kind!r} "
            f"(name={rate.name!r}, denominator={rate.denominator_label!r})."
        )
    return rate


class BinaryConfusionMetrics(BaseModel):
    """Typed binary confusion metrics explicitly separating FOR from FNR."""

    model_config = ConfigDict(frozen=True)

    n_total: int
    tp: int
    fp: int
    tn: int
    fn: int
    false_omission_rate: TypedRate
    false_negative_rate: TypedRate
    false_positive_rate: TypedRate
    precision: TypedRate
    recall: TypedRate


def compute_binary_confusion_metrics(
    y_true: Sequence[bool] | np.ndarray,
    y_pred_positive: Sequence[bool] | np.ndarray,
) -> BinaryConfusionMetrics:
    """Compute binary confusion metrics separating FOR = FN/(FN+TN) and FNR = FN/(FN+TP)."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred_positive, dtype=bool)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError("y_true and y_pred_positive must be 1D arrays of equal length.")

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fn = int(np.sum(yt & (~yp)))

    return BinaryConfusionMetrics(
        n_total=int(len(yt)),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        false_omission_rate=make_typed_rate(
            name="false_omission_rate",
            kind="FOR",
            numerator=fn,
            denominator=fn + tn,
            numerator_label="false_negatives",
            denominator_label="predicted_negative_structures",
        ),
        false_negative_rate=make_typed_rate(
            name="false_negative_rate",
            kind="FNR",
            numerator=fn,
            denominator=fn + tp,
            numerator_label="false_negatives",
            denominator_label="true_positive_structures",
        ),
        false_positive_rate=make_typed_rate(
            name="false_positive_rate",
            kind="FPR",
            numerator=fp,
            denominator=fp + tn,
            numerator_label="false_positives",
            denominator_label="true_negative_structures",
        ),
        precision=make_typed_rate(
            name="precision",
            kind="PRECISION",
            numerator=tp,
            denominator=tp + fp,
            numerator_label="true_positives",
            denominator_label="predicted_positive_structures",
        ),
        recall=make_typed_rate(
            name="recall",
            kind="RECALL",
            numerator=tp,
            denominator=tp + fn,
            numerator_label="true_positives",
            denominator_label="true_positive_structures",
        ),
    )


class TriageDecisionMetrics(BaseModel):
    """Typed 3-way conformal triage metrics (auto_clear, auto_flag, abstain/review).

    Explicitly distinguishes:
    - ``false_omission_rate`` (FOR): ``fn_in_auto_clear / n_auto_clear``
      (destroyed fraction among auto-cleared structures, FN / (FN + TN)).
    - ``false_negative_rate`` (FNR): ``fn_in_auto_clear / n_destroyed``
      (fraction of all destroyed structures erroneously auto-cleared;
      equals FN / (FN + TP) when abstentions are zero).
    """

    model_config = ConfigDict(frozen=True)

    n_total: int
    n_auto_clear: int
    n_auto_flag: int
    n_abstained: int
    n_destroyed: int
    n_non_destroyed: int
    fn_in_auto_clear: int
    tn_in_auto_clear: int
    tp_in_auto_flag: int
    fp_in_auto_flag: int
    destroyed_in_abstained: int
    n_unknown_in_auto_clear: int
    false_omission_rate: TypedRate
    false_negative_rate: TypedRate
    false_omission_rate_excluding_unknown: TypedRate | None = None
    false_omission_rate_any_damage: TypedRate | None = None
    flag_precision: TypedRate
    flag_recall: TypedRate
    auto_clear_coverage: TypedRate
    auto_decision_coverage: TypedRate
    abstention_rate: TypedRate


def compute_triage_metrics(
    y_destroyed: Sequence[bool] | np.ndarray,
    auto_clear: Sequence[bool] | np.ndarray,
    auto_flag: Sequence[bool] | np.ndarray | None = None,
    review: Sequence[bool] | np.ndarray | None = None,
    y_any_damage: Sequence[bool] | np.ndarray | None = None,
    unknown_mask: Sequence[bool] | np.ndarray | None = None,
) -> TriageDecisionMetrics:
    """Compute strongly typed triage metrics with explicit denominators and None on 0/0."""
    y_dest = np.asarray(y_destroyed, dtype=bool)
    ac = np.asarray(auto_clear, dtype=bool)
    if y_dest.ndim != 1 or ac.shape != y_dest.shape:
        raise ValueError("y_destroyed and auto_clear must be 1D arrays of equal length.")

    n = int(len(y_dest))
    af = np.zeros(n, dtype=bool) if auto_flag is None else np.asarray(auto_flag, dtype=bool)
    if af.shape != y_dest.shape:
        raise ValueError("auto_flag must match length of y_destroyed.")
    if np.any(ac & af):
        raise ValueError("auto_clear and auto_flag must be mutually exclusive.")

    rev = ~(ac | af) if review is None else np.asarray(review, dtype=bool)
    if rev.shape != y_dest.shape:
        raise ValueError("review must match length of y_destroyed.")
    if not np.all((ac.astype(int) + af.astype(int) + rev.astype(int)) == 1):
        raise ValueError("auto_clear, auto_flag, and review must partition all units.")

    n_ac = int(np.sum(ac))
    n_af = int(np.sum(af))
    n_rev = int(np.sum(rev))
    n_dest = int(np.sum(y_dest))
    n_non_dest = n - n_dest

    fn_ac = int(np.sum(ac & y_dest))
    tn_ac = int(np.sum(ac & (~y_dest)))
    tp_af = int(np.sum(af & y_dest))
    fp_af = int(np.sum(af & (~y_dest)))
    dest_rev = int(np.sum(rev & y_dest))

    for_excl_unknown: TypedRate | None = None
    n_unk_ac = 0
    if unknown_mask is not None:
        unk = np.asarray(unknown_mask, dtype=bool)
        if unk.shape != y_dest.shape:
            raise ValueError("unknown_mask must match length of y_destroyed.")
        n_unk_ac = int(np.sum(ac & unk))
        known_ac = ac & (~unk)
        for_excl_unknown = make_typed_rate(
            name="false_omission_rate_excluding_unknown",
            kind="FOR",
            numerator=int(np.sum(known_ac & y_dest)),
            denominator=int(np.sum(known_ac)),
            numerator_label="destroyed_in_known_auto_clear",
            denominator_label="known_auto_cleared_structures",
        )

    for_any: TypedRate | None = None
    if y_any_damage is not None:
        y_any = np.asarray(y_any_damage, dtype=bool)
        if y_any.shape != y_dest.shape:
            raise ValueError("y_any_damage must match length of y_destroyed.")
        for_any = make_typed_rate(
            name="false_omission_rate_any_damage",
            kind="FOR",
            numerator=int(np.sum(ac & y_any)),
            denominator=n_ac,
            numerator_label="any_damage_in_auto_clear",
            denominator_label="auto_cleared_structures",
        )

    return TriageDecisionMetrics(
        n_total=n,
        n_auto_clear=n_ac,
        n_auto_flag=n_af,
        n_abstained=n_rev,
        n_destroyed=n_dest,
        n_non_destroyed=n_non_dest,
        fn_in_auto_clear=fn_ac,
        tn_in_auto_clear=tn_ac,
        tp_in_auto_flag=tp_af,
        fp_in_auto_flag=fp_af,
        destroyed_in_abstained=dest_rev,
        n_unknown_in_auto_clear=n_unk_ac,
        false_omission_rate=make_typed_rate(
            name="false_omission_rate",
            kind="FOR",
            numerator=fn_ac,
            denominator=n_ac,
            numerator_label="destroyed_in_auto_clear",
            denominator_label="auto_cleared_structures",
        ),
        false_negative_rate=make_typed_rate(
            name="false_negative_rate",
            kind="FNR",
            numerator=fn_ac,
            denominator=n_dest,
            numerator_label="destroyed_in_auto_clear",
            denominator_label="destroyed_structures",
        ),
        false_omission_rate_excluding_unknown=for_excl_unknown,
        false_omission_rate_any_damage=for_any,
        flag_precision=make_typed_rate(
            name="flag_precision",
            kind="PRECISION",
            numerator=tp_af,
            denominator=n_af,
            numerator_label="destroyed_in_auto_flag",
            denominator_label="auto_flagged_structures",
        ),
        flag_recall=make_typed_rate(
            name="flag_recall",
            kind="RECALL",
            numerator=tp_af,
            denominator=n_dest,
            numerator_label="destroyed_in_auto_flag",
            denominator_label="destroyed_structures",
        ),
        auto_clear_coverage=make_typed_rate(
            name="auto_clear_coverage",
            kind="COVERAGE",
            numerator=n_ac,
            denominator=n,
            numerator_label="auto_cleared_structures",
            denominator_label="total_structures",
        ),
        auto_decision_coverage=make_typed_rate(
            name="auto_decision_coverage",
            kind="COVERAGE",
            numerator=n_ac + n_af,
            denominator=n,
            numerator_label="auto_decided_structures",
            denominator_label="total_structures",
        ),
        abstention_rate=make_typed_rate(
            name="abstention_rate",
            kind="ABSTENTION_RATE",
            numerator=n_rev,
            denominator=n,
            numerator_label="abstained_review_structures",
            denominator_label="total_structures",
        ),
    )


def kish_effective_sample_size(weights: Sequence[float] | np.ndarray) -> float:
    """Compute Kish's effective sample size: (sum w_i)^2 / sum(w_i^2)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if len(w) == 0:
        return 0.0
    total = float(np.sum(w))
    denom = float(np.sum(w * w))
    return (total * total) / denom if denom > 0.0 else 0.0


class PairedMeanCI(BaseModel):
    """Canonical paired cluster mean confidence interval with LOO range and optional sign-flip p."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean: float
    ci_low: float
    ci_high: float
    loo_min: float
    loo_max: float
    sign_flip_p_value: float | None = None
    method: BootstrapMethod
    n_clusters: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    n_bootstrap: int = Field(ge=100)
    seed: int


def _validate_bootstrap_params(alpha: float, n_bootstrap: int) -> None:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}.")


def _compute_loo_bounds(arr: np.ndarray, obs_mean: float) -> tuple[float, float, np.ndarray]:
    if len(arr) == 1:
        return obs_mean, obs_mean, np.array([obs_mean], dtype=np.float64)
    loo_means = (float(np.sum(arr)) - arr) / float(len(arr) - 1)
    return float(np.min(loo_means)), float(np.max(loo_means)), loo_means


def _bca_interval(
    boot_means: np.ndarray,
    loo_means: np.ndarray,
    obs_mean: float,
    alpha: float,
) -> tuple[float, float]:
    n_boot = len(boot_means)
    prop_less = float(np.mean(boot_means < obs_mean))
    eps = 0.5 / float(n_boot)
    z0 = float(stats.norm.ppf(min(max(prop_less, eps), 1.0 - eps)))

    u = float(np.mean(loo_means)) - loo_means
    sum_sq = float(np.sum(u * u))
    accel = 0.0 if sum_sq <= 0.0 else float(np.sum(u * u * u) / (6.0 * (sum_sq**1.5)))

    def _adjusted_prob(prob: float) -> float:
        z_val = float(stats.norm.ppf(prob))
        denom = 1.0 - accel * (z0 + z_val)
        if abs(denom) < 1e-12:
            return 0.0 if z_val < 0.0 else 1.0
        return float(np.clip(stats.norm.cdf(z0 + (z0 + z_val) / denom), 0.0, 1.0))

    alpha_lo = _adjusted_prob(alpha / 2.0)
    alpha_hi = _adjusted_prob(1.0 - alpha / 2.0)
    if alpha_lo > alpha_hi:
        alpha_lo, alpha_hi = alpha_hi, alpha_lo
    return float(np.quantile(boot_means, alpha_lo)), float(np.quantile(boot_means, alpha_hi))


def _studentized_interval(
    arr: np.ndarray,
    samples: np.ndarray,
    boot_means: np.ndarray,
    obs_mean: float,
    alpha: float,
) -> tuple[float, float]:
    n = len(arr)
    obs_se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n >= 2 else 0.0
    if obs_se <= 0.0:
        return obs_mean, obs_mean
    boot_se = np.std(samples, axis=1, ddof=1) / math.sqrt(n)
    valid = boot_se > 0.0
    if not np.any(valid):
        return obs_mean, obs_mean
    t_stats = (boot_means[valid] - obs_mean) / boot_se[valid]
    t_lo = float(np.quantile(t_stats, alpha / 2.0))
    t_hi = float(np.quantile(t_stats, 1.0 - alpha / 2.0))
    return float(obs_mean - t_hi * obs_se), float(obs_mean - t_lo * obs_se)


def _sign_flip_p_value(arr: np.ndarray, *, n_bootstrap: int, seed: int) -> float:
    n = len(arr)
    obs_abs = float(abs(np.ones(n, dtype=np.float64) @ arr))
    tol = 1e-12 * max(1.0, obs_abs)
    if n <= 14:
        ints = np.arange(1 << n, dtype=np.uint32)
        bits = (ints[:, None] >> np.arange(n, dtype=np.uint32)) & 1
        signs = 1.0 - 2.0 * bits.astype(np.float64)
        abs_sums = np.abs(signs @ arr)
        return float(np.mean(abs_sums >= obs_abs - tol))
    sf_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    signs = sf_rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_bootstrap, n))
    abs_sums = np.abs(signs @ arr)
    count_ge = int(np.sum(abs_sums >= obs_abs - tol))
    return float((1 + count_ge) / (1 + n_bootstrap))


def paired_cluster_mean_ci(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 20261214,
    alpha: float = 0.05,
    method: BootstrapMethod = "percentile",
    compute_sign_flip_p: bool = False,
) -> PairedMeanCI:
    """Compute canonical paired cluster mean CI, LOO bounds, and optional sign-flip p-value."""
    _validate_bootstrap_params(alpha, n_bootstrap)
    if method not in ("percentile", "bca", "studentized"):
        raise ValueError(f"method must be 'percentile', 'bca', or 'studentized', got {method!r}.")
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("diffs must be a non-empty 1D sequence.")
    if not np.isfinite(arr).all():
        raise ValueError("diffs must contain only finite values.")

    n = len(arr)
    obs_mean = float(np.mean(arr))
    loo_min, loo_max, loo_means = _compute_loo_bounds(arr, obs_mean)
    sf_p = (
        _sign_flip_p_value(arr, n_bootstrap=n_bootstrap, seed=seed)
        if compute_sign_flip_p
        else None
    )

    if n == 1 or float(np.ptp(arr)) == 0.0:
        ci_low, ci_high = obs_mean, obs_mean
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        samples = arr[idx]
        boot_means = samples.mean(axis=1)
        if method == "percentile":
            ci_low = float(np.quantile(boot_means, alpha / 2.0))
            ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        elif method == "bca":
            ci_low, ci_high = _bca_interval(boot_means, loo_means, obs_mean, alpha)
        else:
            ci_low, ci_high = _studentized_interval(arr, samples, boot_means, obs_mean, alpha)

    return PairedMeanCI(
        mean=obs_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        loo_min=loo_min,
        loo_max=loo_max,
        sign_flip_p_value=sf_p,
        method=method,
        n_clusters=n,
        alpha=float(alpha),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
    )


def adjust_p_values_holm(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiplicity correction preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    vals = [float(p) for p in p_values]
    for idx, val in enumerate(vals):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"p_values[{idx}] must be finite and in [0, 1], got {val!r}.")
    order = sorted(range(m), key=lambda i: vals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        candidate = (m - rank) * vals[orig_idx]
        running_max = min(1.0, max(running_max, candidate))
        adjusted[orig_idx] = running_max
    return adjusted


class PairedClusterBootstrapResult(BaseModel):
    """Result of a fixed-seed paired cluster bootstrap (equal-cluster or pooled nonlinear)."""

    model_config = ConfigDict(frozen=True)

    metric_name: str
    units: str
    aggregation: Literal["equal_cluster", "pooled_nonlinear"]
    higher_is_better: bool
    n_clusters: int
    n_valid_clusters: int
    effective_sample_size: float
    native_candidate: float | None
    native_baseline: float | None
    native_diff: float | None
    native_ci_low: float | None
    native_ci_high: float | None
    oriented_effect: float | None
    oriented_ci_low: float | None
    oriented_ci_high: float | None
    alpha: float
    n_bootstrap: int
    seed: int
    wins: int
    losses: int
    ties: int
    per_cluster_diffs: dict[str, float]
    per_cluster_native_diffs: dict[str, float]
    excluded_clusters: list[str]


def _count_wins_losses_ties(
    oriented_diffs: np.ndarray,
    tie_atol: float,
) -> tuple[int, int, int]:
    wins = int(np.sum(oriented_diffs > tie_atol))
    losses = int(np.sum(oriented_diffs < -tie_atol))
    ties = int(np.sum(np.abs(oriented_diffs) <= tie_atol))
    return wins, losses, ties


def _partition_valid_paired_clusters(
    cids: list[str],
    cand: np.ndarray,
    base: np.ndarray,
    sign: float,
) -> tuple[list[float], list[float], dict[str, float], dict[str, float], list[str]]:
    valid_cand: list[float] = []
    valid_base: list[float] = []
    per_cluster_native: dict[str, float] = {}
    per_cluster_oriented: dict[str, float] = {}
    excluded: list[str] = []
    for cid, cv, bv in zip(cids, cand, base, strict=True):
        if np.isfinite(cv) and np.isfinite(bv):
            valid_cand.append(float(cv))
            valid_base.append(float(bv))
            nd = float(cv - bv)
            per_cluster_native[cid] = nd
            per_cluster_oriented[cid] = float(sign * nd)
        else:
            excluded.append(cid)
    return valid_cand, valid_base, per_cluster_native, per_cluster_oriented, excluded


def paired_cluster_bootstrap_equal(
    cluster_ids: Sequence[str],
    candidate_values: Sequence[float] | np.ndarray,
    baseline_values: Sequence[float] | np.ndarray,
    *,
    metric_name: str,
    units: str = "unitless",
    higher_is_better: bool = True,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 20261213,
    tie_atol: float = 1e-12,
) -> PairedClusterBootstrapResult:
    """Fixed-seed paired bootstrap over equal-weighted cluster-level metric values."""
    _validate_bootstrap_params(alpha, n_bootstrap)

    cids = [str(c) for c in cluster_ids]
    cand = np.asarray(candidate_values, dtype=np.float64)
    base = np.asarray(baseline_values, dtype=np.float64)
    if len(cids) != len(cand) or len(cids) != len(base):
        raise ValueError("cluster_ids, candidate_values, and baseline_values must align.")
    if len(set(cids)) != len(cids):
        raise ValueError(
            "cluster_ids must be unique for equal-cluster bootstrap; "
            "use paired_cluster_bootstrap_pooled for multi-row clusters."
        )

    sign = 1.0 if higher_is_better else -1.0
    valid_cand, valid_base, per_cluster_native, per_cluster_oriented, excluded = (
        _partition_valid_paired_clusters(cids, cand, base, sign)
    )
    n_valid = len(valid_cand)
    if n_valid == 0:
        return PairedClusterBootstrapResult(
            metric_name=metric_name,
            units=units,
            aggregation="equal_cluster",
            higher_is_better=higher_is_better,
            n_clusters=len(cids),
            n_valid_clusters=0,
            effective_sample_size=0.0,
            native_candidate=None,
            native_baseline=None,
            native_diff=None,
            native_ci_low=None,
            native_ci_high=None,
            oriented_effect=None,
            oriented_ci_low=None,
            oriented_ci_high=None,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            seed=seed,
            wins=0,
            losses=0,
            ties=0,
            per_cluster_diffs={},
            per_cluster_native_diffs={},
            excluded_clusters=excluded,
        )

    cand_arr = np.asarray(valid_cand, dtype=np.float64)
    base_arr = np.asarray(valid_base, dtype=np.float64)
    native_diffs = cand_arr - base_arr
    wins, losses, ties = _count_wins_losses_ties(sign * native_diffs, tie_atol)

    native_lo: float | None = None
    native_hi: float | None = None
    oriented_lo: float | None = None
    oriented_hi: float | None = None
    if n_valid >= 2:
        ci = paired_cluster_mean_ci(
            native_diffs, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha, method="percentile"
        )
        native_lo, native_hi = ci.ci_low, ci.ci_high
        oriented_lo, oriented_hi = (
            (native_lo, native_hi) if higher_is_better else (-native_hi, -native_lo)
        )

    native_diff_mean = float(np.mean(native_diffs))
    return PairedClusterBootstrapResult(
        metric_name=metric_name,
        units=units,
        aggregation="equal_cluster",
        higher_is_better=higher_is_better,
        n_clusters=len(cids),
        n_valid_clusters=n_valid,
        effective_sample_size=kish_effective_sample_size(np.ones(n_valid, dtype=np.float64)),
        native_candidate=float(np.mean(cand_arr)),
        native_baseline=float(np.mean(base_arr)),
        native_diff=native_diff_mean,
        native_ci_low=native_lo,
        native_ci_high=native_hi,
        oriented_effect=float(sign * native_diff_mean),
        oriented_ci_low=oriented_lo,
        oriented_ci_high=oriented_hi,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        wins=wins,
        losses=losses,
        ties=ties,
        per_cluster_diffs=per_cluster_oriented,
        per_cluster_native_diffs=per_cluster_native,
        excluded_clusters=excluded,
    )


def _compute_pooled_per_cluster_diffs(
    unique_clusters: list[str],
    cluster_indices: list[np.ndarray],
    y_arr: np.ndarray,
    cand_arr: np.ndarray,
    base_arr: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    sign: float,
) -> tuple[dict[str, float], dict[str, float], list[str]]:
    per_cluster_native: dict[str, float] = {}
    per_cluster_oriented: dict[str, float] = {}
    excluded: list[str] = []
    for cid, idxs in zip(unique_clusters, cluster_indices, strict=True):
        cm = metric_fn(y_arr[idxs], cand_arr[idxs])
        bm = metric_fn(y_arr[idxs], base_arr[idxs])
        if cm is not None and bm is not None and np.isfinite(cm) and np.isfinite(bm):
            nd = float(cm - bm)
            per_cluster_native[cid] = nd
            per_cluster_oriented[cid] = float(sign * nd)
        else:
            excluded.append(cid)
    return per_cluster_native, per_cluster_oriented, excluded


def _run_pooled_bootstrap_bounds(
    cluster_indices: list[np.ndarray],
    y_arr: np.ndarray,
    cand_arr: np.ndarray,
    base_arr: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    *,
    sign: float,
    alpha: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[float | None, float | None, float | None, float | None]:
    n_clusters = len(cluster_indices)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    boot_native_list: list[float] = []
    for b in range(n_bootstrap):
        sampled_idx = np.concatenate([cluster_indices[k] for k in draws[b]])
        bc = metric_fn(y_arr[sampled_idx], cand_arr[sampled_idx])
        bb = metric_fn(y_arr[sampled_idx], base_arr[sampled_idx])
        if bc is not None and bb is not None and np.isfinite(bc) and np.isfinite(bb):
            boot_native_list.append(float(bc - bb))
    if len(boot_native_list) < max(10, int(0.5 * n_bootstrap)):
        return None, None, None, None
    boot_native = np.asarray(boot_native_list, dtype=np.float64)
    boot_oriented = sign * boot_native
    return (
        float(np.quantile(boot_native, alpha / 2.0)),
        float(np.quantile(boot_native, 1.0 - alpha / 2.0)),
        float(np.quantile(boot_oriented, alpha / 2.0)),
        float(np.quantile(boot_oriented, 1.0 - alpha / 2.0)),
    )


def paired_cluster_bootstrap_pooled(
    cluster_ids: Sequence[Any],
    y_true: Sequence[Any] | np.ndarray,
    candidate_pred: Sequence[Any] | np.ndarray,
    baseline_pred: Sequence[Any] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    *,
    metric_name: str,
    units: str = "unitless",
    higher_is_better: bool = True,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 20261213,
    tie_atol: float = 1e-12,
) -> PairedClusterBootstrapResult:
    """Fixed-seed paired cluster bootstrap recomputing a pooled nonlinear metric in every resample.

    Resamples whole clusters (incidents or episodes) with replacement, pools all rows
    from the resampled clusters, and recomputes ``metric_fn`` inside each bootstrap draw.
    """
    _validate_bootstrap_params(alpha, n_bootstrap)

    c_arr = np.asarray([str(c) for c in cluster_ids], dtype=object)
    y_arr = np.asarray(y_true)
    cand_arr = np.asarray(candidate_pred)
    base_arr = np.asarray(baseline_pred)
    n = len(c_arr)
    if not (len(y_arr) == n and len(cand_arr) == n and len(base_arr) == n):
        raise ValueError("cluster_ids, y_true, candidate_pred, and baseline_pred must align.")

    unique_clusters = sorted(set(c_arr.tolist()))
    cluster_indices: list[np.ndarray] = [np.flatnonzero(c_arr == cid) for cid in unique_clusters]
    cluster_sizes = np.asarray([len(idx) for idx in cluster_indices], dtype=np.float64)
    sign = 1.0 if higher_is_better else -1.0

    obs_cand_raw = metric_fn(y_arr, cand_arr)
    obs_base_raw = metric_fn(y_arr, base_arr)
    obs_cand = None if obs_cand_raw is None or not np.isfinite(obs_cand_raw) else float(obs_cand_raw)
    obs_base = None if obs_base_raw is None or not np.isfinite(obs_base_raw) else float(obs_base_raw)
    obs_native_diff = (
        None if obs_cand is None or obs_base is None else float(obs_cand - obs_base)
    )
    obs_oriented = None if obs_native_diff is None else float(sign * obs_native_diff)

    per_cluster_native, per_cluster_oriented, excluded = _compute_pooled_per_cluster_diffs(
        unique_clusters, cluster_indices, y_arr, cand_arr, base_arr, metric_fn, sign
    )
    oriented_cluster_vals = np.asarray(list(per_cluster_oriented.values()), dtype=np.float64)
    wins, losses, ties = _count_wins_losses_ties(oriented_cluster_vals, tie_atol)

    n_clusters = len(unique_clusters)
    if n_clusters >= 2 and obs_native_diff is not None:
        native_lo, native_hi, oriented_lo, oriented_hi = _run_pooled_bootstrap_bounds(
            cluster_indices,
            y_arr,
            cand_arr,
            base_arr,
            metric_fn,
            sign=sign,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    else:
        native_lo = native_hi = oriented_lo = oriented_hi = None

    return PairedClusterBootstrapResult(
        metric_name=metric_name,
        units=units,
        aggregation="pooled_nonlinear",
        higher_is_better=higher_is_better,
        n_clusters=n_clusters,
        n_valid_clusters=len(per_cluster_native),
        effective_sample_size=kish_effective_sample_size(cluster_sizes),
        native_candidate=obs_cand,
        native_baseline=obs_base,
        native_diff=obs_native_diff,
        native_ci_low=native_lo,
        native_ci_high=native_hi,
        oriented_effect=obs_oriented,
        oriented_ci_low=oriented_lo,
        oriented_ci_high=oriented_hi,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        wins=wins,
        losses=losses,
        ties=ties,
        per_cluster_diffs=per_cluster_oriented,
        per_cluster_native_diffs=per_cluster_native,
        excluded_clusters=excluded,
    )


class ClaimDecision(BaseModel):
    """Outcome of Plan v4 Section 4 ordered statistical decision rules."""

    model_config = ConfigDict(frozen=True)

    claim_id: str
    state: ClaimState
    primary_rule: DecisionRuleMode
    is_exploratory: bool
    oriented_effect: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    decision_threshold: float = 0.0
    equivalence_margin: float | None = None
    n_independent_units: int | None = None
    min_independent_units: int | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    statement: str


def _collect_claim_blocking_reasons(
    *,
    required_checks: dict[str, CheckStatus] | None,
    protocol_violations: Sequence[str],
    has_observed_truth: bool,
    missing_evidence_reasons: Sequence[str],
    ci_low: float | None,
    ci_high: float | None,
    primary_rule: DecisionRuleMode,
    decision_threshold: float,
    equivalence_margin: float | None,
    n_independent_units: int | None,
    min_independent_units: int | None,
) -> tuple[list[str], list[str], list[str]]:
    checks = required_checks or {}
    invalid_reasons: list[str] = []
    missing_reasons: list[str] = list(missing_evidence_reasons)

    for check_name, status in sorted(checks.items()):
        if status == CheckStatus.FAIL:
            invalid_reasons.append(f"required_check_failed:{check_name}")
        elif status == CheckStatus.NOT_RUN:
            missing_reasons.append(f"required_check_not_run:{check_name}")

    invalid_reasons.extend(f"protocol_violation:{v}" for v in protocol_violations)
    if decision_threshold < 0.0 or not np.isfinite(decision_threshold):
        invalid_reasons.append(f"invalid_decision_threshold:{decision_threshold}")

    _validate_margin_reasons(primary_rule, equivalence_margin, invalid_reasons)
    _validate_support_and_ci_reasons(
        has_observed_truth=has_observed_truth,
        ci_low=ci_low,
        ci_high=ci_high,
        n_independent_units=n_independent_units,
        min_independent_units=min_independent_units,
        invalid_reasons=invalid_reasons,
        missing_reasons=missing_reasons,
    )

    all_blocking = list(invalid_reasons)
    if not has_observed_truth:
        all_blocking.append("no_observed_truth")
    all_blocking.extend(missing_reasons)
    return invalid_reasons, missing_reasons, all_blocking


def _validate_margin_reasons(
    primary_rule: DecisionRuleMode,
    equivalence_margin: float | None,
    invalid_reasons: list[str],
) -> None:
    margin_valid = (
        equivalence_margin is not None
        and np.isfinite(equivalence_margin)
        and equivalence_margin > 0.0
    )
    if primary_rule == "equivalence" and not margin_valid:
        invalid_reasons.append("equivalence_rule_requires_prespecified_positive_margin")
    elif primary_rule != "equivalence" and equivalence_margin is not None and not margin_valid:
        invalid_reasons.append(f"invalid_equivalence_margin:{equivalence_margin}")


def _validate_support_and_ci_reasons(
    *,
    has_observed_truth: bool,
    ci_low: float | None,
    ci_high: float | None,
    n_independent_units: int | None,
    min_independent_units: int | None,
    invalid_reasons: list[str],
    missing_reasons: list[str],
) -> None:
    if (
        n_independent_units is not None
        and min_independent_units is not None
        and n_independent_units < min_independent_units
    ):
        missing_reasons.append(
            f"insufficient_independent_units:{n_independent_units}<{min_independent_units}"
        )
    if not has_observed_truth:
        return
    if ci_low is None or ci_high is None or not np.isfinite(ci_low) or not np.isfinite(ci_high):
        missing_reasons.append("missing_confidence_interval")
    elif ci_low > ci_high:
        invalid_reasons.append(f"inverted_confidence_interval:[{ci_low},{ci_high}]")


def _resolve_observed_claim(
    *,
    qualifier: str,
    primary_rule: DecisionRuleMode,
    ci_low: float,
    ci_high: float,
    decision_threshold: float,
    equivalence_margin: float | None,
) -> tuple[ClaimState, str]:
    if primary_rule == "equivalence":
        assert equivalence_margin is not None
        if ci_low > -equivalence_margin and ci_high < equivalence_margin:
            return (
                ClaimState.PRACTICALLY_EQUIVALENT,
                f"{qualifier}: PRACTICALLY_EQUIVALENT — paired interval "
                f"[{ci_low:.4f}, {ci_high:.4f}] lies wholly within prespecified "
                f"margin (+/-{equivalence_margin:.4f}).",
            )
        return (
            ClaimState.INCONCLUSIVE,
            f"{qualifier}: INCONCLUSIVE — paired interval "
            f"[{ci_low:.4f}, {ci_high:.4f}] does not fall wholly within "
            f"prespecified equivalence margin (+/-{equivalence_margin:.4f}).",
        )

    boundary = math.nextafter(decision_threshold, math.inf) if decision_threshold else 0.0
    if ci_low > boundary:
        return (
            ClaimState.SUPERIOR,
            f"{qualifier}: SUPERIOR — paired interval "
            f"[{ci_low:.4f}, {ci_high:.4f}] lies wholly above "
            f"+{decision_threshold:.4f}.",
        )
    if ci_high < -boundary:
        return (
            ClaimState.INFERIOR,
            f"{qualifier}: INFERIOR — paired interval "
            f"[{ci_low:.4f}, {ci_high:.4f}] lies wholly below "
            f"-{decision_threshold:.4f}.",
        )
    return (
        ClaimState.INCONCLUSIVE,
        f"{qualifier}: INCONCLUSIVE — paired interval "
        f"[{ci_low:.4f}, {ci_high:.4f}] does not clear decision threshold "
        f"(+/-{decision_threshold:.4f}); a zero-crossing interval never "
        "establishes practical equivalence.",
    )


def evaluate_claim_decision(
    *,
    claim_id: str,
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
    is_exploratory: bool = True,
) -> ClaimDecision:
    """Apply Plan v4 Section 4 statistical decision rules strictly in order.

    Order of rules (retaining ALL blocking reasons across stages):
    1. ``INVALID_EVALUATION`` — any required check is FAIL, protocol violated,
       or invalid decision rule configuration (e.g. equivalence rule without margin).
    2. ``FORECAST_NO_TRUTH`` — valid prospective scenario with no observed truth.
    3. ``INSUFFICIENT_EVIDENCE`` — any required check is NOT_RUN, missing input/
       comparator/replay level, missing CI, or independent units below minimum.
    4. ``PRACTICALLY_EQUIVALENT`` — ONLY when ``primary_rule == 'equivalence'``
       with a prespecified positive ``equivalence_margin`` and interval wholly
       inside ``(-equivalence_margin, +equivalence_margin)``.
    5. ``SUPERIOR`` / ``INFERIOR`` — when ``primary_rule == 'directional'`` and
       interval lies wholly above ``+decision_threshold`` or below
       ``-decision_threshold``.
    6. ``INCONCLUSIVE`` — valid comparison that cannot resolve the question
       (including any zero-crossing confidence interval).

    Never infers equivalence from overlapping intervals or a zero-crossing CI.
    """
    invalid_reasons, missing_reasons, all_blocking = _collect_claim_blocking_reasons(
        required_checks=required_checks,
        protocol_violations=protocol_violations,
        has_observed_truth=has_observed_truth,
        missing_evidence_reasons=missing_evidence_reasons,
        ci_low=ci_low,
        ci_high=ci_high,
        primary_rule=primary_rule,
        decision_threshold=decision_threshold,
        equivalence_margin=equivalence_margin,
        n_independent_units=n_independent_units,
        min_independent_units=min_independent_units,
    )
    qualifier = "Exploratory historical audit" if is_exploratory else "Confirmatory evaluation"
    out_ci_low, out_ci_high = ci_low, ci_high

    if invalid_reasons:
        state = ClaimState.INVALID_EVALUATION
        blocking = all_blocking
        statement = (
            f"{qualifier}: INVALID_EVALUATION — blocked by "
            f"{', '.join(invalid_reasons)}. Diagnostic preserved."
        )
    elif not has_observed_truth:
        state = ClaimState.FORECAST_NO_TRUTH
        out_ci_low = out_ci_high = None
        blocking = all_blocking
        statement = (
            f"{qualifier}: FORECAST_NO_TRUTH — valid prospective scenario "
            "with no observed outcome; no skill verdict is available."
        )
    elif missing_reasons:
        state = ClaimState.INSUFFICIENT_EVIDENCE
        blocking = all_blocking
        statement = (
            f"{qualifier}: INSUFFICIENT_EVIDENCE — blocked by "
            f"{', '.join(missing_reasons)}."
        )
    else:
        assert ci_low is not None and ci_high is not None
        blocking = []
        state, statement = _resolve_observed_claim(
            qualifier=qualifier,
            primary_rule=primary_rule,
            ci_low=ci_low,
            ci_high=ci_high,
            decision_threshold=decision_threshold,
            equivalence_margin=equivalence_margin,
        )

    return ClaimDecision(
        claim_id=claim_id,
        state=state,
        primary_rule=primary_rule,
        is_exploratory=is_exploratory,
        oriented_effect=oriented_effect,
        ci_low=out_ci_low,
        ci_high=out_ci_high,
        decision_threshold=decision_threshold,
        equivalence_margin=equivalence_margin,
        n_independent_units=n_independent_units,
        min_independent_units=min_independent_units,
        blocking_reasons=blocking,
        statement=statement,
    )
