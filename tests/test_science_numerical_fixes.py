"""Regression tests for Astra SCIENCE.md numerical correctness fixes (E2 zero-RMSE & E5 conformal quantile)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from honua_fire.studies.e2_dfmc import _evaluate_protocol_a_comparison
from honua_fire.studies.e5_mosquito import conformal_quantile, fit_zero_label_conformal


def test_e2_equal_episode_preserves_zero_rmse_episode() -> None:
    """A legitimate 0.0 RMSE episode must NEVER be dropped via `or math.nan`."""
    df = pd.DataFrame(
        {
            "episode_id": list("abcdef"),
            "dfmc_10h_pct": [1.0] * 6,
            "pred_a": [1.0] + [2.0] * 5,
            "pred_b": [2.0] * 6,
        }
    )
    out = _evaluate_protocol_a_comparison(
        df,
        subset="all_episodes",
        hrrr_product="f01",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hourly_hrrr_vs_daily_gridmet",
        cand_col="pred_a",
        base_col="pred_b",
        exclusions={},
        required_checks={},
        n_bootstrap=2000,
        seed=20261213,
    )
    assert out.n_episodes == 6
    assert out.bootstrap.n_valid_clusters == 6
    assert out.bootstrap.native_diff == pytest.approx(-1.0 / 6.0, abs=1e-9)
    assert out.delta_rmse == pytest.approx(-1.0 / 6.0, abs=1e-4)
    assert out.candidate_rmse == pytest.approx(5.0 / 6.0, abs=1e-4)
    assert out.baseline_rmse == pytest.approx(1.0, abs=1e-4)


def test_e2_protocol_a_enforces_identical_finite_rows_for_both_arms() -> None:
    """Candidate and baseline must be scored on identical finite rows in both equal-episode and pooled modes."""
    df = pd.DataFrame(
        {
            "episode_id": ["e1", "e1", "e2", "e2"],
            "dfmc_10h_pct": [10.0, 10.0, 10.0, 10.0],
            "pred_a": [10.0, np.nan, 11.0, 11.0],
            "pred_b": [10.0, 20.0, 11.0, 11.0],
        }
    )
    for agg in ("equal_episode", "pooled"):
        out = _evaluate_protocol_a_comparison(
            df,
            subset="all_episodes",
            hrrr_product="f01",
            learner="hgbr",
            aggregation=agg,
            comparison="hourly_hrrr_vs_daily_gridmet",
            cand_col="pred_a",
            base_col="pred_b",
            exclusions={},
            required_checks={},
            n_bootstrap=500,
            seed=20261213,
        )
        # Row 1 (NaN in pred_a) must be dropped from pred_b too, leaving identical predictions on finite rows.
        assert out.bootstrap.native_diff == pytest.approx(0.0, abs=1e-12)
        assert out.delta_rmse == pytest.approx(0.0, abs=1e-12)


def test_e5_conformal_quantile_exact_v2_vs_historical_wave2_v1() -> None:
    """Verify exact finite-sample split-conformal rank k=ceil((n+1)*(1-alpha)) vs versioned Wave-2 rule."""
    # Exact split-conformal rank (default: split_conformal_exact_v2) on bounded scores i/(n+1) at alpha=0.05
    expected_v2 = {
        15: 1.0,          # k = ceil(16 * 0.95) = 16 > 15 -> conservative upper bound 1.0
        19: 19.0 / 20.0,  # k = ceil(20 * 0.95) = 19 -> s[18] = 0.95
        100: 96.0 / 101.0,  # k = ceil(101 * 0.95) = 96 -> s[95] = 96/101
    }
    expected_v1 = {
        15: 15.0 / 16.0,    # 0.9375 (historical Wave-2 clipped quantile)
        19: 19.0 / 20.0,    # 0.95
        100: 97.0 / 101.0,  # off-by-one higher quantile in historical Wave-2
    }

    for n, exp_exact in expected_v2.items():
        scores = np.arange(1, n + 1, dtype=np.float64) / (n + 1)
        # Default uses exact split-conformal v2
        assert conformal_quantile(scores, 0.05) == pytest.approx(exp_exact, abs=1e-12)
        assert conformal_quantile(
            scores, 0.05, quantile_rule="split_conformal_exact_v2"
        ) == pytest.approx(exp_exact, abs=1e-12)
        # Historical v1 remains available explicitly for faithful archived Wave-2 reproduction
        assert conformal_quantile(
            scores, 0.05, quantile_rule="historical_wave2_v1"
        ) == pytest.approx(expected_v1[n], abs=1e-12)

    # Empty / all-NaN returns conservative upper bound 1.0
    assert conformal_quantile(np.array([], dtype=np.float64), 0.05) == 1.0
    assert conformal_quantile(np.array([np.nan, np.inf]), 0.05) == 1.0

    # Validation guards
    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile(np.array([0.1, 0.2]), 0.0)
    with pytest.raises(ValueError, match="Unknown quantile_rule"):
        conformal_quantile(np.array([0.1, 0.2]), 0.05, quantile_rule="unknown_rule")  # type: ignore[arg-type]

    # fit_zero_label_conformal records and forwards quantile_rule
    cal_probs = np.concatenate([1.0 - np.arange(1, 16) / 16.0, np.arange(1, 16) / 16.0])
    cal_y = np.array([True] * 15 + [False] * 15)
    cal_fires = np.array(["f1"] * 30)
    res_v2 = fit_zero_label_conformal(cal_probs, cal_y, cal_fires, alpha=0.05)
    res_v1 = fit_zero_label_conformal(
        cal_probs, cal_y, cal_fires, alpha=0.05, quantile_rule="historical_wave2_v1"
    )
    assert res_v2["quantile_rule"] == "split_conformal_exact_v2"
    assert res_v2["q1"] == 1.0 and res_v2["q0"] == 1.0
    assert res_v1["quantile_rule"] == "historical_wave2_v1"
    assert res_v1["q1"] == pytest.approx(15.0 / 16.0, abs=1e-12)
    assert res_v1["q0"] == pytest.approx(15.0 / 16.0, abs=1e-12)
