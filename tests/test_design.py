"""Tests for the design error-rate simulation check (rule R5)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from prior_helper import example_prior_work
from scipy import stats as scipy_stats

from honua_fire.claims import CheckStatus
from honua_fire.contract import (
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
)
from honua_fire.design import (
    DESIGN_MAX_CLUSTERS,
    DESIGN_SEED,
    DESIGN_TRIALS,
    check_design,
    false_better_rate,
)

_HEX_A = "a" * 64
_HEX_B = "b" * 64


def _make_contract(
    *,
    null_shape: Shape = Shape.NORMAL,
    min_clusters: int = 6,
    alpha: float = 0.05,
    family_size: int = 1,
) -> Contract:
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-design",
        study_id="study-design",
        question="Does cand beat base under the declared null shape?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=Inference(
            alpha=alpha,
            family_size=family_size,
            min_clusters=min_clusters,
            null_shape=null_shape,
        ),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=_HEX_A,
            enrolment_digest=_HEX_B,
        ),
        status=Status.CONFIRMATORY,
    )


def _independent_false_better_rate(
    shape: Shape, n_clusters: int, level: float, trials: int, seed: int
) -> float:
    """Plain per-trial loop over the same draws to independently compute false_better_rate."""
    rng = np.random.default_rng(seed)
    size = (trials, n_clusters)
    if shape == Shape.NORMAL:
        draws = rng.standard_normal(size)
    elif shape == Shape.HEAVY_TAILED:
        draws = rng.standard_t(3.0, size=size)
    else:
        draws = -(rng.lognormal(0.0, 1.0, size=size) - math.exp(0.5))
    t_crit = float(scipy_stats.t.ppf(1.0 - (1.0 - level) / 2.0, n_clusters - 1))
    hits = 0
    for row in draws:
        mean = sum(float(x) for x in row) / n_clusters
        var = sum((float(x) - mean) ** 2 for x in row) / (n_clusters - 1)
        half = t_crit * math.sqrt(var) / math.sqrt(n_clusters)
        if mean - half > 0.0:
            hits += 1
    return hits / trials


def test_design_constants_and_rate_calibration_bounds() -> None:
    """R5: normal rates lie between 0.02 and 0.03 while left-skewed at 6 clusters exceeds 0.10."""
    assert DESIGN_TRIALS == 20_000
    assert DESIGN_SEED == 20261215
    assert DESIGN_MAX_CLUSTERS == 500

    rate_norm_6 = false_better_rate(Shape.NORMAL, 6, 0.95)
    rate_norm_30 = false_better_rate(Shape.NORMAL, 30, 0.95)
    assert 0.02 < rate_norm_6 < 0.03
    assert 0.02 < rate_norm_30 < 0.03

    rate_skew_6 = false_better_rate(Shape.LEFT_SKEWED, 6, 0.95)
    assert rate_skew_6 > 0.10

    rate_heavy_6 = false_better_rate(Shape.HEAVY_TAILED, 6, 0.95)
    assert rate_heavy_6 < 0.05


def test_false_better_rate_determinism_seed_sensitivity_and_exact_loop_match() -> None:
    """R5: false_better_rate repeats identically, varies with seed, and matches a plain loop."""
    r1 = false_better_rate(Shape.NORMAL, 6, 0.95, trials=500, seed=101)
    r2 = false_better_rate(Shape.NORMAL, 6, 0.95, trials=500, seed=101)
    r_other = false_better_rate(Shape.NORMAL, 6, 0.95, trials=500, seed=202)
    assert r1 == r2
    assert r1 != r_other

    for shape in (Shape.NORMAL, Shape.HEAVY_TAILED, Shape.LEFT_SKEWED):
        for n_clusters, level, seed in ((2, 0.90, 7), (6, 0.95, 42), (12, 0.9875, 99)):
            got = false_better_rate(shape, n_clusters, level, trials=250, seed=seed)
            expected = _independent_false_better_rate(shape, n_clusters, level, 250, seed)
            assert got == expected


def test_false_better_rate_refusals_and_boundaries() -> None:
    """R5: false_better_rate refuses bad shapes, counts, levels, trials, seeds, and booleans."""
    # Boundaries succeed
    assert 0.0 <= false_better_rate(Shape.NORMAL, 2, 0.95, trials=1, seed=0) <= 1.0
    assert (
        0.0 <= false_better_rate(Shape.NORMAL, DESIGN_MAX_CLUSTERS, 0.95, trials=5, seed=0) <= 1.0
    )

    for bad_shape in ("normal", "left_skewed", None, 1, True):
        with pytest.raises(ValueError):
            false_better_rate(bad_shape, 6, 0.95, trials=10)  # type: ignore[arg-type]

    for bad_n in (1, 0, -5, DESIGN_MAX_CLUSTERS + 1, True, False, 6.0, "6", None):
        with pytest.raises(ValueError):
            false_better_rate(Shape.NORMAL, bad_n, 0.95, trials=10)  # type: ignore[arg-type]

    for bad_level in (0.0, 1.0, -0.5, 1.5, float("nan"), float("inf"), True, False, "0.95", None):
        with pytest.raises(ValueError):
            false_better_rate(Shape.NORMAL, 6, bad_level, trials=10)  # type: ignore[arg-type]

    for bad_trials in (0, -1, True, False, 10.0, "10", None):
        with pytest.raises(ValueError):
            false_better_rate(Shape.NORMAL, 6, 0.95, trials=bad_trials)  # type: ignore[arg-type]

    for bad_seed in (-1, True, False, 1.0, "1", None):
        with pytest.raises(ValueError):
            false_better_rate(Shape.NORMAL, 6, 0.95, trials=10, seed=bad_seed)  # type: ignore[arg-type]


def test_check_design_pass_fail_cap_and_refusals() -> None:
    """R5: check_design passes normal and heavy-tailed, fails left-skewed, and caps min_clusters."""
    for shape in (Shape.NORMAL, Shape.HEAVY_TAILED):
        ctr = _make_contract(null_shape=shape, min_clusters=6)
        res = check_design(ctr)
        assert res.check == "design.error_rate"
        assert res.status == CheckStatus.PASS
        assert res.reason == ""
        assert res.stamp is None

    # Left-skewed fails at 6 and at 50 clusters, naming shape, n, rate, limit, and paired t
    for n_clusters in (6, 50):
        ctr = _make_contract(null_shape=Shape.LEFT_SKEWED, min_clusters=n_clusters)
        res = check_design(ctr)
        expected_rate = false_better_rate(Shape.LEFT_SKEWED, n_clusters, ctr.level)
        expected_limit = 1.0 - ctr.level
        assert res.check == "design.error_rate"
        assert res.status == CheckStatus.FAIL
        assert res.stamp is None
        assert "left_skewed" in res.reason
        assert str(n_clusters) in res.reason
        assert f"{expected_rate:.4f}" in res.reason
        assert f"{expected_limit:.4f}" in res.reason
        assert "paired t-interval" in res.reason

    # Family size > 1 uses limit = 1 - contract.level (= alpha / family_size)
    ctr_fam = _make_contract(
        null_shape=Shape.LEFT_SKEWED, min_clusters=8, alpha=0.05, family_size=4
    )
    res_fam = check_design(ctr_fam)
    assert res_fam.status == CheckStatus.FAIL
    assert f"{1.0 - ctr_fam.level:.4f}" in res_fam.reason

    # min_clusters above DESIGN_MAX_CLUSTERS uses the cap (500), never raises
    ctr_cap_ok = _make_contract(null_shape=Shape.NORMAL, min_clusters=DESIGN_MAX_CLUSTERS + 100)
    res_cap_ok = check_design(ctr_cap_ok)
    assert res_cap_ok.status == CheckStatus.PASS
    assert res_cap_ok.reason == ""

    ctr_cap_fail = _make_contract(
        null_shape=Shape.LEFT_SKEWED,
        min_clusters=DESIGN_MAX_CLUSTERS + 100,
        alpha=0.05,
        family_size=4,
    )
    res_cap_fail = check_design(ctr_cap_fail)
    cap_rate = false_better_rate(Shape.LEFT_SKEWED, DESIGN_MAX_CLUSTERS, ctr_cap_fail.level)
    assert res_cap_fail.status == CheckStatus.FAIL
    assert str(DESIGN_MAX_CLUSTERS) in res_cap_fail.reason
    assert str(DESIGN_MAX_CLUSTERS + 100) not in res_cap_fail.reason
    assert f"{cap_rate:.4f}" in res_cap_fail.reason
    assert f"{1.0 - ctr_cap_fail.level:.4f}" in res_cap_fail.reason

    # Non-Contract refused
    for bad in (None, "contract", {}, 42):
        with pytest.raises(ValueError):
            check_design(bad)  # type: ignore[arg-type]


def test_check_design_fails_when_rate_between_limit_and_one_and_a_half_times() -> None:
    """R5: check_design fails when simulated rate lies in (limit, 1.5 * limit)."""
    ctr = _make_contract(null_shape=Shape.LEFT_SKEWED, min_clusters=200)
    limit = 1.0 - ctr.level
    rate = false_better_rate(Shape.LEFT_SKEWED, 200, ctr.level)
    assert limit < rate < 1.5 * limit
    res = check_design(ctr)
    assert res.status == CheckStatus.FAIL
    assert "left_skewed" in res.reason
    assert f"{rate:.4f}" in res.reason
