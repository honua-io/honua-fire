"""Design-level error-rate check under the declared null shape (rule R5)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as scipy_stats

from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import Contract, Shape

__all__ = [
    "DESIGN_TRIALS",
    "DESIGN_SEED",
    "DESIGN_MAX_CLUSTERS",
    "false_better_rate",
    "check_design",
]

DESIGN_TRIALS = 20_000
DESIGN_SEED = 20261215
DESIGN_MAX_CLUSTERS = 500


def false_better_rate(
    shape: Shape,
    n_clusters: int,
    level: float,
    *,
    trials: int = DESIGN_TRIALS,
    seed: int = DESIGN_SEED,
) -> float:
    """Simulate the false-superiority rate of the paired t-interval under a null shape."""
    if not isinstance(shape, Shape):
        raise ValueError("shape must be a Shape")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int):
        raise ValueError("n_clusters must be an integer")
    if n_clusters < 2 or n_clusters > DESIGN_MAX_CLUSTERS:
        raise ValueError(f"n_clusters must be between 2 and {DESIGN_MAX_CLUSTERS}")
    if isinstance(level, bool) or not isinstance(level, int | float):
        raise ValueError("level must be a real number")
    lvl = float(level)
    if not math.isfinite(lvl) or not (0.0 < lvl < 1.0):
        raise ValueError("level must be strictly between 0 and 1")
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rng = np.random.default_rng(seed)
    size = (trials, n_clusters)
    if shape == Shape.NORMAL:
        d = rng.standard_normal(size)
    elif shape == Shape.HEAVY_TAILED:
        d = rng.standard_t(3.0, size=size)
    else:
        d = -(rng.lognormal(0.0, 1.0, size=size) - math.exp(0.5))
    mean = d.mean(axis=1)
    half = (
        scipy_stats.t.ppf(1 - (1 - lvl) / 2, n_clusters - 1)
        * d.std(axis=1, ddof=1)
        / math.sqrt(n_clusters)
    )
    return float(np.mean(mean - half > 0))


def check_design(contract: Contract) -> CheckResult:
    """Check whether the planned test holds its error rate under the declared null shape."""
    if not isinstance(contract, Contract):
        raise ValueError("contract must be a Contract")
    shape = contract.inference.null_shape
    n = min(contract.inference.min_clusters, DESIGN_MAX_CLUSTERS)
    rate = false_better_rate(shape, n, contract.level)
    limit = 1.0 - contract.level
    if rate > limit:
        reason = (
            f"Under null shape {shape.value} with {n} clusters, the simulated false-better "
            f"rate is {rate:.4f} (limit {limit:.4f}); the paired t-interval cannot decide "
            f"a study of this design."
        )
        return CheckResult(check="design.error_rate", status=CheckStatus.FAIL, reason=reason)
    return CheckResult(check="design.error_rate", status=CheckStatus.PASS)
