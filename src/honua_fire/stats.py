"""Cluster-level statistical inference and metric computation (rule R5)."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import stats as scipy_stats

from honua_fire.contract import Contract, Metric, cluster_digest
from honua_fire.predictions import PredictionSet, TruthSet, align

__all__ = [
    "SIGN_FLIP_EXACT_MAX",
    "SIGN_FLIP_RESAMPLES",
    "SIGN_FLIP_SEED",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "Interval",
    "ClusterValue",
    "Comparison",
    "metric_value",
    "paired_t_interval",
    "percentile_bootstrap_interval",
    "sign_flip_p_value",
    "compare",
]

SIGN_FLIP_EXACT_MAX = 20
SIGN_FLIP_RESAMPLES = 100_000
SIGN_FLIP_SEED = 20261214
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261214

_SIGN_FLIP_TOL_SCALE = 1e-12


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class Interval(_StrictModel):
    """Two-sided confidence interval on the cluster-mean difference."""

    low: float
    high: float
    level: float
    method: Literal["paired_t", "percentile_bootstrap"]

    @model_validator(mode="after")
    def _check_bounds(self) -> Interval:
        if not (0.0 < self.level < 1.0):
            raise ValueError("level must be strictly between 0 and 1")
        if self.low > self.high:
            raise ValueError("interval low must not exceed high")
        return self


class ClusterValue(_StrictModel):
    """Per-cluster metric values and oriented candidate-vs-baseline difference."""

    cluster_id: str
    n_units: int
    candidate: float | None
    baseline: float | None
    difference: float | None


class Comparison(_StrictModel):
    """Cluster-level comparison summary computed under a frozen contract."""

    contract_digest: str
    metric: Metric
    units: str
    candidate: str
    baseline: str
    clusters: tuple[ClusterValue, ...]
    undefined_clusters: tuple[str, ...]
    n_clusters: int
    effect: float | None
    interval: Interval | None
    wins: int
    losses: int
    ties: int
    worst_cluster: str | None
    worst_difference: float | None
    leave_one_out_low: float | None
    leave_one_out_high: float | None
    sign_flip_p: float | None
    sign_flip_exact: bool | None
    synthetic: bool


def _to_finite_1d(values: Sequence[float] | NDArray[np.float64], label: str) -> NDArray[np.float64]:
    if isinstance(values, str | bytes):
        raise ValueError(f"{label} must be a sequence of real numbers")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{label} must be one-dimensional")
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.number):
            raise ValueError(f"{label} must contain real numbers")
        if np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(f"{label} must contain real numbers")
        arr = values.astype(np.float64, copy=False)
    else:
        converted: list[float] = []
        for item in values:
            if isinstance(item, bool) or not isinstance(
                item, int | float | np.integer | np.floating
            ):
                raise ValueError(f"{label} must contain real numbers")
            converted.append(float(item))
        arr = np.asarray(converted, dtype=np.float64)
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _check_level(level: float) -> float:
    if isinstance(level, bool) or not isinstance(level, int | float):
        raise ValueError("level must be a real number")
    as_float = float(level)
    if not math.isfinite(as_float) or not (0.0 < as_float < 1.0):
        raise ValueError("level must be strictly between 0 and 1")
    return as_float


def _check_binary_truth(truth: NDArray[np.float64], metric: Metric) -> None:
    if not bool(np.all((truth == 0.0) | (truth == 1.0))):
        raise ValueError(f"{metric.value} requires binary truth values in {{0, 1}}")


def _compute_auroc(truth: NDArray[np.float64], prediction: NDArray[np.float64]) -> float | None:
    _check_binary_truth(truth, Metric.AUROC)
    pos_mask = truth == 1.0
    n_pos = int(np.count_nonzero(pos_mask))
    n_neg = int(truth.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = np.asarray(scipy_stats.rankdata(prediction, method="average"), dtype=np.float64)
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / float(n_pos * n_neg)


def metric_value(
    metric: Metric,
    truth: NDArray[np.float64],
    prediction: NDArray[np.float64],
) -> float | None:
    """Compute a single metric value for one group of truth and predictions."""
    if not isinstance(metric, Metric):
        raise ValueError(f"unsupported metric: {metric!r}")
    t = _to_finite_1d(truth, "truth")
    p = _to_finite_1d(prediction, "prediction")
    if t.shape != p.shape:
        raise ValueError("truth and prediction must have the same length")
    if t.size == 0:
        return None
    if metric == Metric.RMSE:
        return float(np.sqrt(np.mean((p - t) ** 2)))
    if metric == Metric.MAE:
        return float(np.mean(np.abs(p - t)))
    if metric == Metric.BRIER:
        _check_binary_truth(t, Metric.BRIER)
        if not bool(np.all((p >= 0.0) & (p <= 1.0))):
            raise ValueError("brier predictions must lie in [0, 1]")
        return float(np.mean((p - t) ** 2))
    return _compute_auroc(t, p)


def paired_t_interval(differences: Sequence[float], level: float) -> Interval:
    """Two-sided paired t-interval on cluster differences."""
    d = _to_finite_1d(differences, "differences")
    lvl = _check_level(level)
    if d.size < 2:
        raise ValueError("paired_t_interval requires at least 2 finite values")
    if bool(np.all(d == d[0])):
        val = float(d[0])
        return Interval(low=val, high=val, level=lvl, method="paired_t")
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    t_crit = float(scipy_stats.t.ppf(1.0 - (1.0 - lvl) / 2.0, df=d.size - 1))
    half_width = t_crit * sd / math.sqrt(d.size)
    return Interval(low=mean - half_width, high=mean + half_width, level=lvl, method="paired_t")


def percentile_bootstrap_interval(
    differences: Sequence[float],
    level: float,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Interval:
    """Pinned percentile bootstrap interval on cluster differences."""
    d = _to_finite_1d(differences, "differences")
    lvl = _check_level(level)
    if d.size < 2:
        raise ValueError("percentile_bootstrap_interval requires at least 2 finite values")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    index = rng.integers(0, d.size, size=(n_resamples, d.size))
    means = d[index].mean(axis=1)
    tail = (1.0 - lvl) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return Interval(
        low=float(low),
        high=float(high),
        level=lvl,
        method="percentile_bootstrap",
    )


@functools.lru_cache(maxsize=4)
def _sign_flip_matrix(n: int, resamples: int, seed: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(resamples, n))
    signs.flags.writeable = False
    return signs


def sign_flip_p_value(differences: Sequence[float]) -> tuple[float, bool]:
    """Two-sided sign-flip p-value: exact up to SIGN_FLIP_EXACT_MAX, Monte Carlo above."""
    d = _to_finite_1d(differences, "differences")
    n = int(d.size)
    if n < 1:
        raise ValueError("sign_flip_p_value requires at least 1 finite value")
    observed = abs(float(np.sum(d)))
    threshold = observed - _SIGN_FLIP_TOL_SCALE * max(1.0, observed)
    if n <= SIGN_FLIP_EXACT_MAX:
        buf = np.empty(1 << (n - 1), dtype=np.float64)
        buf[0] = d[0]
        size = 1
        for value in d[1:]:
            buf[size : 2 * size] = buf[:size] - value
            buf[:size] += value
            size *= 2
        count = int(np.count_nonzero(np.abs(buf) >= threshold))
        return count / float(buf.size), True
    signs = _sign_flip_matrix(n, SIGN_FLIP_RESAMPLES, SIGN_FLIP_SEED)
    count = int(np.count_nonzero(np.abs(signs @ d) >= threshold))
    return (1 + count) / float(1 + SIGN_FLIP_RESAMPLES), False


def _orient_difference(metric: Metric, candidate: float, baseline: float) -> float:
    if metric == Metric.AUROC:
        return candidate - baseline
    return baseline - candidate


def _check_contract_alignment(
    contract: Contract,
    unit_ids: tuple[str, ...],
    cluster_ids: tuple[str, ...],
    units: str,
) -> None:
    if units != contract.metric.units:
        raise ValueError(
            f"data units ({units!r}) do not match contract units ({contract.metric.units!r})"
        )
    unit_ns = contract.unit.namespace
    if any(uid.partition(":")[0] != unit_ns for uid in unit_ids):
        raise ValueError(f"unit namespace mismatch; expected {unit_ns!r}")
    cluster_ns = contract.cluster.namespace
    if any(cid.partition(":")[0] != cluster_ns for cid in cluster_ids):
        raise ValueError(f"cluster namespace mismatch; expected {cluster_ns!r}")
    actual_digest = cluster_digest(cluster_ids)
    if actual_digest != contract.split.scored_clusters_digest:
        raise ValueError("scored cluster set does not match contract scored_clusters_digest")


def _cluster_values(
    contract: Contract,
    cluster_ids: tuple[str, ...],
    truth: NDArray[np.float64],
    cand_pred: NDArray[np.float64],
    base_pred: NDArray[np.float64],
) -> tuple[tuple[ClusterValue, ...], tuple[str, ...]]:
    grouped: dict[str, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        grouped.setdefault(cid, []).append(idx)
    results: list[ClusterValue] = []
    undefined: list[str] = []
    for cid in sorted(grouped):
        indices = np.asarray(grouped[cid], dtype=np.intp)
        t_sub = truth[indices]
        c_val = metric_value(contract.metric.name, t_sub, cand_pred[indices])
        b_val = metric_value(contract.metric.name, t_sub, base_pred[indices])
        if c_val is None or b_val is None:
            diff: float | None = None
            undefined.append(cid)
        else:
            diff = _orient_difference(contract.metric.name, c_val, b_val)
        results.append(
            ClusterValue(
                cluster_id=cid,
                n_units=int(indices.size),
                candidate=c_val,
                baseline=b_val,
                difference=diff,
            )
        )
    return tuple(results), tuple(undefined)


def compare(contract: Contract, predictions: PredictionSet, truth: TruthSet) -> Comparison:
    """Compare candidate and baseline arms per cluster under a frozen contract."""
    aligned = align(predictions, truth, (contract.arms.candidate, contract.arms.baseline))
    _check_contract_alignment(contract, aligned.unit_id, aligned.cluster_id, aligned.units)
    clusters, undefined = _cluster_values(
        contract,
        aligned.cluster_id,
        aligned.truth,
        aligned.predictions[contract.arms.candidate],
        aligned.predictions[contract.arms.baseline],
    )
    defined = [(cv.cluster_id, cv.difference) for cv in clusters if cv.difference is not None]
    n_clusters = len(defined)
    diff_list = [val for _, val in defined]
    diffs = np.asarray(diff_list, dtype=np.float64)
    wins = int(np.count_nonzero(diffs > 0.0))
    losses = int(np.count_nonzero(diffs < 0.0))
    ties = int(np.count_nonzero(diffs == 0.0))
    effect = float(np.mean(diffs)) if n_clusters > 0 else None
    interval = paired_t_interval(diff_list, contract.level) if n_clusters >= 2 else None
    worst_cluster: str | None = None
    worst_difference: float | None = None
    if defined:
        worst_cluster, worst_difference = min(defined, key=lambda item: (item[1], item[0]))
    loo_low: float | None = None
    loo_high: float | None = None
    if n_clusters >= 2:
        loo_means = [float(np.mean(np.delete(diffs, idx))) for idx in range(n_clusters)]
        loo_low = min(loo_means)
        loo_high = max(loo_means)
    sf_p: float | None = None
    sf_exact: bool | None = None
    if n_clusters > 0:
        sf_p, sf_exact = sign_flip_p_value(diff_list)
    return Comparison(
        contract_digest=contract.digest(),
        metric=contract.metric.name,
        units=aligned.units,
        candidate=contract.arms.candidate,
        baseline=contract.arms.baseline,
        clusters=clusters,
        undefined_clusters=undefined,
        n_clusters=n_clusters,
        effect=effect,
        interval=interval,
        wins=wins,
        losses=losses,
        ties=ties,
        worst_cluster=worst_cluster,
        worst_difference=worst_difference,
        leave_one_out_low=loo_low,
        leave_one_out_high=loo_high,
        sign_flip_p=sf_p,
        sign_flip_exact=sf_exact,
        synthetic=aligned.synthetic,
    )
