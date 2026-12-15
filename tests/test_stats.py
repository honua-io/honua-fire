"""Tests for metrics, intervals, sign-flip p-values, and cluster comparison (rule R5)."""

from __future__ import annotations

import itertools
import math
import time
from datetime import UTC, datetime

import numpy as np
import pytest
from scipy import stats as scipy_stats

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
    Split,
    SplitKind,
    Timing,
    TimingMode,
    cluster_digest,
)
from honua_fire.predictions import make_predictions, make_truth
from honua_fire.stats import (
    SIGN_FLIP_EXACT_MAX,
    SIGN_FLIP_RESAMPLES,
    SIGN_FLIP_SEED,
    compare,
    metric_value,
    paired_t_interval,
    percentile_bootstrap_interval,
    sign_flip_p_value,
)

T0 = datetime(2024, 7, 1, 12, 0, tzinfo=UTC)


def _contract_for(
    metric: Metric,
    cluster_ids: list[str],
    *,
    units: str = "score",
    min_clusters: int = 6,
) -> Contract:
    return Contract(
        schema_version=SCHEMA_VERSION,
        contract_id="ctr-r5",
        study_id="study-r5",
        question="Does candidate beat baseline?",
        unit=Entity(namespace="u", description="unit"),
        cluster=Entity(namespace="c", description="cluster"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=metric, units=units),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=min_clusters),
        timing=Timing(mode=TimingMode.HINDCAST),
        split=Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=cluster_digest(cluster_ids)),
    )


def _brute_auroc(truth: np.ndarray, score: np.ndarray) -> float:
    positives = score[truth == 1.0]
    negatives = score[truth == 0.0]
    wins = 0.0
    for p_val in positives:
        for n_val in negatives:
            if p_val > n_val:
                wins += 1.0
            elif p_val == n_val:
                wins += 0.5
    return wins / float(len(positives) * len(negatives))


def test_metric_value_known_answers_and_ties() -> None:
    """R5: rmse, mae, brier and auroc match hand and brute-force values including ties."""
    t_reg = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    p_reg = np.array([2.0, 0.0, 6.0], dtype=np.float64)
    assert metric_value(Metric.RMSE, t_reg, p_reg) == pytest.approx(math.sqrt(14.0 / 3.0))
    assert metric_value(Metric.MAE, t_reg, p_reg) == pytest.approx(2.0)

    t_bin = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    p_prob = np.array([0.1, 0.8, 0.6, 0.4], dtype=np.float64)
    assert metric_value(Metric.BRIER, t_bin, p_prob) == pytest.approx(0.0925)

    # AUROC with ties, including arbitrary non-[0, 1] scores
    t_auc = np.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    p_auc = np.array([-2.0, 5.0, 5.0, 5.0, 10.0], dtype=np.float64)
    assert metric_value(Metric.AUROC, t_auc, p_auc) == pytest.approx(_brute_auroc(t_auc, p_auc))
    assert metric_value(Metric.AUROC, t_auc, p_auc) == pytest.approx(5.0 / 6.0)

    # Empty arrays and one-class AUROC return None
    empty = np.array([], dtype=np.float64)
    for m in Metric:
        assert metric_value(m, empty, empty) is None
    assert metric_value(Metric.AUROC, np.array([1.0, 1.0]), np.array([0.2, 0.8])) is None
    assert metric_value(Metric.AUROC, np.array([0.0, 0.0]), np.array([0.2, 0.8])) is None


def test_metric_value_refusals() -> None:
    """R5: metric_value refuses non-finite values, length mismatch, and out-of-range inputs."""
    with pytest.raises(ValueError):
        metric_value(Metric.RMSE, np.array([1.0, float("nan")]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        metric_value(Metric.MAE, np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        metric_value(Metric.AUROC, np.array([0.0, 2.0]), np.array([0.1, 0.9]))
    with pytest.raises(ValueError):
        metric_value(Metric.BRIER, np.array([0.5, 1.0]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        metric_value(Metric.BRIER, np.array([0.0, 1.0]), np.array([-0.01, 0.5]))
    with pytest.raises(ValueError):
        metric_value(Metric.BRIER, np.array([0.0, 1.0]), np.array([0.5, 1.01]))


def test_paired_t_interval_against_scipy_and_formula() -> None:
    """R5: paired_t_interval matches scipy ttest_1samp and the textbook formula."""
    diffs = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    for level in (0.90, 0.95, 0.9875):
        iv = paired_t_interval(diffs, level)
        ref = scipy_stats.ttest_1samp(diffs, 0.0).confidence_interval(confidence_level=level)
        assert iv.low == pytest.approx(float(ref.low), rel=1e-12, abs=1e-12)
        assert iv.high == pytest.approx(float(ref.high), rel=1e-12, abs=1e-12)
        assert iv.level == pytest.approx(level)
        assert iv.method == "paired_t"

    # Hand formula check on [1, 2, 3, 4]: mean=2.5, s=sqrt(5/3), n=4, df=3
    hand_d = [1.0, 2.0, 3.0, 4.0]
    t_crit = float(scipy_stats.t.ppf(0.975, df=3))
    half = t_crit * math.sqrt(5.0 / 3.0) / 2.0
    hand_iv = paired_t_interval(hand_d, 0.95)
    assert hand_iv.low == pytest.approx(2.5 - half, abs=1e-12)
    assert hand_iv.high == pytest.approx(2.5 + half, abs=1e-12)

    # Equal values produce exact zero-width interval even for 0.1
    const_iv = paired_t_interval([0.1, 0.1, 0.1], 0.95)
    assert const_iv.low == 0.1
    assert const_iv.high == 0.1

    for bad_d, bad_level in (
        ([1.0], 0.95),
        ([1.0, float("inf")], 0.95),
        ([1.0, 2.0], 1.0),
        ([1.0, 2.0], 0.0),
    ):
        with pytest.raises(ValueError):
            paired_t_interval(bad_d, bad_level)


def test_percentile_bootstrap_replayed_and_near_exact_enumeration() -> None:
    """R5: percentile bootstrap matches pinned NumPy replay and exact small-sample distribution."""
    diffs = np.array([1.0, 2.0, 5.0], dtype=np.float64)
    level = 0.90
    seed = 777
    n_resamples = 2500

    iv = percentile_bootstrap_interval(diffs.tolist(), level, n_resamples=n_resamples, seed=seed)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    low, high = np.quantile(means, [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0])
    assert iv.low == pytest.approx(float(low), abs=1e-15)
    assert iv.high == pytest.approx(float(high), abs=1e-15)
    assert iv.method == "percentile_bootstrap"

    # Compare large resample against full exact enumeration of all 3^3 = 27 resamples
    exact_means = np.array(
        [sum(triple) / 3.0 for triple in itertools.product(diffs.tolist(), repeat=3)],
        dtype=np.float64,
    )
    exact_low, exact_high = np.quantile(exact_means, [0.1, 0.9])
    large_iv = percentile_bootstrap_interval(diffs.tolist(), 0.80, n_resamples=40_000, seed=42)
    assert abs(large_iv.low - float(exact_low)) < 0.05
    assert abs(large_iv.high - float(exact_high)) < 0.05

    with pytest.raises(ValueError):
        percentile_bootstrap_interval([1.0], 0.95)
    with pytest.raises(ValueError):
        percentile_bootstrap_interval([1.0, 2.0], 0.95, n_resamples=0)


def test_sign_flip_exact_enumeration_speed_and_monte_carlo() -> None:
    """R5: sign-flip matches brute-force enumeration, runs fast at 20, and replays pinned MC."""
    for sample in (
        [2.5],
        [1.0, -0.5, 2.0, 0.5],
        [0.0, 0.0, 0.0],
        [-3.0, -1.0, 0.5, -2.0, -0.5, -1.5],
    ):
        p, exact = sign_flip_p_value(sample)
        assert exact is True
        obs = abs(sum(sample))
        tol = 1e-12 * max(1.0, obs)
        hits = sum(
            1
            for signs in itertools.product((-1.0, 1.0), repeat=len(sample))
            if abs(sum(s * v for s, v in zip(signs, sample, strict=True))) >= obs - tol
        )
        assert p == pytest.approx(hits / (2 ** len(sample)), abs=1e-15)

    # Exact branch at SIGN_FLIP_EXACT_MAX = 20: analytic answer and speed check (< 0.1s)
    ones = [1.0] * SIGN_FLIP_EXACT_MAX
    t0 = time.perf_counter()
    p20, exact20 = sign_flip_p_value(ones)
    elapsed = time.perf_counter() - t0
    assert exact20 is True
    assert p20 == pytest.approx(2.0 / (2**SIGN_FLIP_EXACT_MAX), abs=1e-15)
    assert elapsed < 0.1

    # Monte Carlo branch above 20 values matches pinned NumPy replay
    d25 = np.linspace(-0.2, 0.8, 25, dtype=np.float64)
    p_mc, exact_mc = sign_flip_p_value(d25.tolist())
    assert exact_mc is False
    rng = np.random.default_rng(SIGN_FLIP_SEED)
    signs = rng.choice([-1.0, 1.0], size=(SIGN_FLIP_RESAMPLES, len(d25)))
    obs = abs(float(np.sum(d25)))
    tol = 1e-12 * max(1.0, obs)
    expected_p = (1 + int(np.count_nonzero(np.abs(signs @ d25) >= obs - tol))) / (
        1 + SIGN_FLIP_RESAMPLES
    )
    assert p_mc == pytest.approx(expected_p, abs=1e-15)

    with pytest.raises(ValueError):
        sign_flip_p_value([])
    with pytest.raises(ValueError):
        sign_flip_p_value([1.0, float("nan")])


def test_compare_cluster_equal_weight_vs_pooled_disagreement() -> None:
    """R5: compare weights every cluster once even when a huge cluster dominates pooled rows."""
    unit_ids: list[str] = []
    cluster_ids: list[str] = []
    truth_vals: list[float] = []
    cand_vals: list[float] = []
    base_vals: list[float] = []

    # Cluster c0 has 100 units where candidate is worse (err 2 vs 0 -> diff = -2)
    for i in range(100):
        unit_ids.append(f"u:big_{i:03d}")
        cluster_ids.append("c:0")
        truth_vals.append(0.0)
        cand_vals.append(2.0)
        base_vals.append(0.0)
    # Clusters c1..c5 each have 2 units where candidate is better (err 0 vs 1 -> diff = +1)
    for c in range(1, 6):
        for i in range(2):
            unit_ids.append(f"u:s{c}_{i}")
            cluster_ids.append(f"c:{c}")
            truth_vals.append(0.0)
            cand_vals.append(0.0)
            base_vals.append(1.0)

    pooled_cand_mae = float(np.mean(np.abs(np.array(cand_vals) - np.array(truth_vals))))
    pooled_base_mae = float(np.mean(np.abs(np.array(base_vals) - np.array(truth_vals))))
    assert pooled_base_mae - pooled_cand_mae < 0.0  # pooled favors baseline

    preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * len(unit_ids) + ["base"] * len(unit_ids),
            "valid_at": [T0] * (2 * len(unit_ids)),
            "prediction": cand_vals + base_vals,
        },
        units="score",
        synthetic=False,
        run_id="r-pool",
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="score",
        synthetic=False,
        label_version="v1",
    )
    contract = _contract_for(Metric.MAE, cluster_ids)
    comp = compare(contract, preds, truth)
    assert comp.n_clusters == 6
    assert comp.effect == pytest.approx((-2.0 + 5.0) / 6.0)
    assert comp.effect is not None and comp.effect > 0.0
    assert (comp.wins, comp.losses, comp.ties) == (5, 1, 0)
    assert comp.worst_cluster == "c:0"
    assert comp.worst_difference == pytest.approx(-2.0)
    assert comp.leave_one_out_low == pytest.approx((-2.0 + 4.0) / 5.0)
    assert comp.leave_one_out_high == pytest.approx(5.0 / 5.0)


def test_compare_orientations_worst_tie_undefined_and_refusals() -> None:
    """R5: compare orients all four metrics, breaks worst ties by id, and handles refusals."""
    # Construct 3 clusters for AUROC: c:a and c:b tied at diff -0.5, c:z undefined (all zeros)
    unit_ids = ["u:a1", "u:a2", "u:b1", "u:b2", "u:z1", "u:z2"]
    cluster_ids = ["c:a", "c:a", "c:b", "c:b", "c:z", "c:z"]
    truth_vals = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    cand_vals = [0.5, 0.5, 0.5, 0.5, 0.2, 0.8]  # AUROC=0.5 on c:a and c:b
    base_vals = [0.1, 0.9, 0.1, 0.9, 0.2, 0.8]  # AUROC=1.0 on c:a and c:b

    preds = make_predictions(
        {
            "unit_id": unit_ids + unit_ids,
            "cluster_id": cluster_ids + cluster_ids,
            "arm": ["cand"] * 6 + ["base"] * 6,
            "valid_at": [T0] * 12,
            "prediction": cand_vals + base_vals,
        },
        units="prob",
        synthetic=True,
        run_id="r-auc",
    )
    truth = make_truth(
        {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": truth_vals},
        units="prob",
        synthetic=False,
        label_version="v1",
    )
    auc_contract = _contract_for(Metric.AUROC, cluster_ids, units="prob")
    comp_auc = compare(auc_contract, preds, truth)
    assert comp_auc.undefined_clusters == ("c:z",)
    assert comp_auc.n_clusters == 2
    assert comp_auc.effect == pytest.approx(-0.5)  # candidate - baseline = 0.5 - 1.0
    assert comp_auc.worst_cluster == "c:a"  # tie broken by smaller cluster_id
    assert comp_auc.synthetic is True

    # Orientation for RMSE, MAE, BRIER: baseline - candidate > 0 when candidate has lower error
    p_low_err = make_predictions(
        {
            "unit_id": ["u:1", "u:2", "u:1", "u:2"],
            "cluster_id": ["c:1", "c:2", "c:1", "c:2"],
            "arm": ["cand", "cand", "base", "base"],
            "valid_at": [T0] * 4,
            "prediction": [0.1, 0.9, 0.4, 0.6],
        },
        units="prob",
        synthetic=False,
        run_id="r-err",
    )
    t_bin = make_truth(
        {"unit_id": ["u:1", "u:2"], "cluster_id": ["c:1", "c:2"], "truth": [0.0, 1.0]},
        units="prob",
        synthetic=False,
        label_version="v1",
    )
    for m in (Metric.RMSE, Metric.MAE, Metric.BRIER):
        c_m = _contract_for(m, ["c:1", "c:2"], units="prob")
        comp_m = compare(c_m, p_low_err, t_bin)
        assert comp_m.effect is not None and comp_m.effect > 0.0

    # Refusals: wrong units, wrong unit namespace, wrong cluster namespace, wrong cluster digest
    with pytest.raises(ValueError):
        compare(_contract_for(Metric.RMSE, ["c:1", "c:2"], units="other"), p_low_err, t_bin)
    bad_unit_ns = Contract.model_validate_json(
        _contract_for(Metric.RMSE, ["c:1", "c:2"], units="prob")
        .model_copy(update={"unit": Entity(namespace="wrong", description="x")})
        .canonical_json()
    )
    with pytest.raises(ValueError):
        compare(bad_unit_ns, p_low_err, t_bin)
    bad_cluster_ns = Contract.model_validate_json(
        _contract_for(Metric.RMSE, ["c:1", "c:2"], units="prob")
        .model_copy(update={"cluster": Entity(namespace="wrong", description="x")})
        .canonical_json()
    )
    with pytest.raises(ValueError):
        compare(bad_cluster_ns, p_low_err, t_bin)
    with pytest.raises(ValueError):
        compare(_contract_for(Metric.RMSE, ["c:1", "c:2", "c:3"], units="prob"), p_low_err, t_bin)


def test_compare_zero_and_one_defined_clusters() -> None:
    """R5: compare handles zero and one defined clusters with None interval and loo bounds."""
    # All clusters single-class under AUROC -> 0 defined clusters
    p0 = make_predictions(
        {
            "unit_id": ["u:1", "u:2", "u:1", "u:2"],
            "cluster_id": ["c:1", "c:2", "c:1", "c:2"],
            "arm": ["cand", "cand", "base", "base"],
            "valid_at": [T0] * 4,
            "prediction": [0.2, 0.8, 0.3, 0.7],
        },
        units="prob",
        synthetic=False,
        run_id="r0",
    )
    t0 = make_truth(
        {"unit_id": ["u:1", "u:2"], "cluster_id": ["c:1", "c:2"], "truth": [0.0, 1.0]},
        units="prob",
        synthetic=False,
        label_version="v1",
    )
    comp0 = compare(_contract_for(Metric.AUROC, ["c:1", "c:2"], units="prob"), p0, t0)
    assert comp0.n_clusters == 0
    assert comp0.undefined_clusters == ("c:1", "c:2")
    assert comp0.effect is None and comp0.interval is None
    assert comp0.worst_cluster is None and comp0.worst_difference is None
    assert comp0.leave_one_out_low is None and comp0.leave_one_out_high is None
    assert comp0.sign_flip_p is None and comp0.sign_flip_exact is None

    # One defined cluster -> effect and sign_flip_p defined, interval and loo None
    p1 = make_predictions(
        {
            "unit_id": ["u:1", "u:2", "u:3", "u:1", "u:2", "u:3"],
            "cluster_id": ["c:1", "c:1", "c:2", "c:1", "c:1", "c:2"],
            "arm": ["cand"] * 3 + ["base"] * 3,
            "valid_at": [T0] * 6,
            "prediction": [0.1, 0.9, 0.5, 0.9, 0.1, 0.5],
        },
        units="prob",
        synthetic=False,
        run_id="r1",
    )
    t1 = make_truth(
        {
            "unit_id": ["u:1", "u:2", "u:3"],
            "cluster_id": ["c:1", "c:1", "c:2"],
            "truth": [0.0, 1.0, 0.0],
        },
        units="prob",
        synthetic=False,
        label_version="v1",
    )
    comp1 = compare(_contract_for(Metric.AUROC, ["c:1", "c:2"], units="prob"), p1, t1)
    assert comp1.n_clusters == 1
    assert comp1.undefined_clusters == ("c:2",)
    assert comp1.effect == pytest.approx(1.0)
    assert comp1.interval is None
    assert comp1.leave_one_out_low is None and comp1.leave_one_out_high is None
    assert comp1.sign_flip_p == pytest.approx(1.0) and comp1.sign_flip_exact is True
