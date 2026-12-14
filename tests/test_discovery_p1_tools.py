"""Tests for Stage 3 P1 discovery modules: regime, info_value, and failure_analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from honua_fire.discovery.failure_analysis import run_automated_failure_analysis
from honua_fire.discovery.info_value import (
    diagnose_primary_bottleneck,
    evaluate_dynamic_vs_frozen_weather_control,
    evaluate_lever_gain,
    evaluate_sensor_ablation,
)
from honua_fire.discovery.regime import (
    assess_regime_shift,
    characterize_cohort_regimes,
    characterize_fire_regime,
    summarize_regime_distribution,
)
from honua_fire.metrics.typed_metrics import (
    PairedMeanCI,
    adjust_p_values_holm,
    paired_cluster_mean_ci,
)


def test_regime_preserves_unknown_landscape_and_flags_ood_shift() -> None:
    # Unmapped EPA / NaN tags must stay explicitly 'unknown', never coerced to forest/other.
    unmapped = pd.DataFrame(
        {
            "landscape_class": [None, "unmapped", "NA", "Forest"],
            "building_density_per_km2": [25.0, 30.0, 28.0, 35.0],
            "edge_gap_m": [40.0, 45.0, 50.0, 38.0],
            "canopy_cover_pct": [60.0, 62.0, 58.0, 65.0],
            "slope_deg": [15.0, 18.0, 16.0, 20.0],
            "vpd_kpa": [2.5, 2.6, 2.4, 2.7],
            "has_usable_optical": [True, True, False, True],
            "has_viirs_thermal": [True, True, True, True],
        }
    )
    prof_unmapped = characterize_fire_regime(unmapped, incident_id="UNMAPPED_CA")
    assert prof_unmapped.unknown_landscape_share == 0.75
    assert "unknown" in prof_unmapped.landscape_shares

    # Build a California forest training cohort vs an in-dist forest target vs an OOD urban target.
    train_rows = []
    for idx in range(10):
        train_rows.append(
            {
                "incident_id": f"TR_{idx:02d}",
                "landscape_class": "forest",
                "building_density_per_km2": 30.0 + idx * 2.0,
                "edge_gap_m": 42.0 + idx * 1.5,
                "canopy_cover_pct": 65.0 + (idx % 3) * 2.0,
                "slope_deg": 18.0 + (idx % 4),
                "vpd_kpa": 2.6 + 0.05 * idx,
                "has_usable_optical": True,
                "has_viirs_thermal": True,
            }
        )
    train_profiles = characterize_cohort_regimes(pd.DataFrame(train_rows))
    in_dist = characterize_fire_regime(
        pd.DataFrame([train_rows[4] | {"incident_id": "IN_DIST"}]),
        incident_id="IN_DIST",
    )
    ood_urban = characterize_fire_regime(
        pd.DataFrame(
            [
                {
                    "incident_id": "OOD_URBAN_WIND",
                    "landscape_class": "urban",
                    "building_density_per_km2": 1200.0,
                    "edge_gap_m": 4.0,
                    "canopy_cover_pct": 8.0,
                    "slope_deg": 2.0,
                    "vpd_kpa": 5.2,
                    "has_usable_optical": False,
                    "has_viirs_thermal": True,
                }
            ]
        ),
        incident_id="OOD_URBAN_WIND",
    )
    rep_in = assess_regime_shift(in_dist, train_profiles)
    rep_ood = assess_regime_shift(ood_urban, train_profiles)
    assert rep_in.verdict == "IN_DISTRIBUTION"
    assert rep_ood.verdict == "OUT_OF_DISTRIBUTION"
    assert rep_ood.unseen_landscape_class is True
    assert rep_ood.max_abs_robust_z is not None and rep_ood.max_abs_robust_z > 3.5

    dist_sum = summarize_regime_distribution([*train_profiles, prof_unmapped])
    assert dist_sum["n_incidents"] == 11
    assert dist_sum["incidents_with_high_unknown_landscape"] == 1


def test_info_value_sensor_placebo_bottleneck_and_frozen_weather_control() -> None:
    # 1. Sensor beats no-sensor AND spatial placebo -> SENSOR_VALUE_SUPPORTED
    base = [20.0 + i * 0.5 for i in range(12)]
    good_sensor = [b + 6.0 for b in base]
    placebo_weak = [b + 1.0 for b in base]
    s_good = evaluate_sensor_ablation(
        sensor_name="viirs_thermal_d3",
        with_sensor_by_cluster=good_sensor,
        without_sensor_by_cluster=base,
        placebo_by_cluster=placebo_weak,
        target_margin=2.0,
    )
    assert s_good.verdict == "SENSOR_VALUE_SUPPORTED"

    # 2. Sensor beats no-sensor, but shifted placebo matches it -> PLACEBO_NOT_CLEARED
    s_confounded = evaluate_sensor_ablation(
        sensor_name="shifted_confounded_sensor",
        with_sensor_by_cluster=good_sensor,
        without_sensor_by_cluster=base,
        placebo_by_cluster=good_sensor,
        target_margin=2.0,
    )
    assert s_confounded.verdict == "PLACEBO_NOT_CLEARED"

    # 3. Bottleneck diagnosis ranks feedback/latency above flat optical model upgrade
    lev_model = evaluate_lever_gain(
        lever_name="clay_4x_vs_linear",
        category="model_upgrade",
        candidate_by_cluster=[b - 0.3 for b in base],
        baseline_by_cluster=base,
        actionable_share=0.06,
        target_margin=1.0,
    )
    lev_feedback = evaluate_lever_gain(
        lever_name="delayed_local_reports",
        category="feedback_quality",
        candidate_by_cluster=[b + 9.5 for b in base],
        baseline_by_cluster=base,
        actionable_share=0.80,
        target_margin=2.0,
    )
    diag = diagnose_primary_bottleneck([lev_model, lev_feedback])
    assert diag.primary_bottleneck == "feedback_quality"
    assert diag.top_lever_name == "delayed_local_reports"

    # 4. Dynamic vs frozen pre-issue weather control (Earth-2 test)
    rng = np.random.default_rng(20261214)
    rows_frozen_wins = []
    rows_dynamic_wins = []
    for st in range(10):
        for _ in range(12):
            b_err = float(rng.normal(0.0, 2.8))
            d_err = float(rng.normal(0.0, 2.2))
            rows_frozen_wins.append(
                {
                    "station_id": f"ST_{st:02d}",
                    "calibrated_baseline_err": b_err,
                    "dynamic_model_err": d_err,
                    "frozen_preissue_err": d_err * 0.99,  # frozen field matches dynamic!
                }
            )
            rows_dynamic_wins.append(
                {
                    "station_id": f"ST_{st:02d}",
                    "calibrated_baseline_err": b_err,
                    "dynamic_model_err": float(rng.normal(0.0, 1.5)),
                    "frozen_preissue_err": float(rng.normal(0.0, 2.3)),
                }
            )
    res_frozen = evaluate_dynamic_vs_frozen_weather_control(
        pd.DataFrame(rows_frozen_wins), model_name="corrdiff_static_bias_only"
    )
    assert res_frozen.verdict == "FROZEN_FIELD_EXPLAINS_GAIN"

    res_dyn = evaluate_dynamic_vs_frozen_weather_control(
        pd.DataFrame(rows_dynamic_wins), model_name="corrdiff_dynamic_true"
    )
    assert res_dyn.verdict == "DYNAMIC_SKILL_SUPPORTED"


def test_automated_failure_analysis_catches_two_fire_dominance_and_outages() -> None:
    # Mirror Mill + Mountain supplying 25 of 33 detections + zero-coverage outage failures.
    records = []
    for idx in range(10):
        if idx < 2:
            gain = 12.5
            cov = 0.95
            land = "forest"
        elif idx < 5:
            gain = -2.0
            cov = 0.0
            land = "urban"
        else:
            gain = 1.0
            cov = 0.85
            land = "forest"
        records.append(
            {
                "incident_id": f"FIRE_{idx:02d}",
                "candidate_score": 30.0 + gain,
                "baseline_score": 30.0,
                "landscape_class": land,
                "optical_usable_share": cov,
                "era": "2021_25",
            }
        )
    rep = run_automated_failure_analysis(
        pd.DataFrame(records),
        comparison_name="clay_vs_linear_day14",
    )
    codes = {f.code for f in rep.findings}
    assert rep.influence.dominated_by_few_incidents is True
    assert rep.influence.top_2_share_of_positive_net_gain is not None
    assert rep.influence.top_2_share_of_positive_net_gain > 0.5
    assert "OUTLIER_INCIDENT_DOMINANCE" in codes
    assert "SENSOR_OUTAGE_FAILURE" in codes
    assert "REGIME_SIGN_REVERSAL" in codes


def test_paired_cluster_mean_ci_methods_and_sign_flip_p() -> None:
    diffs = np.array([0.5, 1.0, 1.2, 1.5, 2.0, 9.8], dtype=float)

    # Percentile method reproduces exact seeded numpy integer resampling sequence & LOO bounds.
    ci_pct = paired_cluster_mean_ci(diffs, n_bootstrap=5_000, seed=20261214, alpha=0.05)
    assert isinstance(ci_pct, PairedMeanCI)
    rng = np.random.default_rng(20261214)
    idx = rng.integers(0, len(diffs), size=(5_000, len(diffs)))
    expected_boot = diffs[idx].mean(axis=1)
    assert ci_pct.mean == pytest.approx(float(np.mean(diffs)), abs=1e-12)
    assert ci_pct.ci_low == pytest.approx(float(np.quantile(expected_boot, 0.025)), abs=1e-12)
    assert ci_pct.ci_high == pytest.approx(float(np.quantile(expected_boot, 0.975)), abs=1e-12)
    expected_loo = [(float(np.sum(diffs)) - float(d)) / (len(diffs) - 1) for d in diffs]
    assert ci_pct.loo_min == pytest.approx(min(expected_loo), abs=1e-12)
    assert ci_pct.loo_max == pytest.approx(max(expected_loo), abs=1e-12)
    assert ci_pct.sign_flip_p_value is None
    assert ci_pct.method == "percentile"
    assert ci_pct.n_clusters == len(diffs)

    # BCa adjusts for right-skewed outlier influence and stays ordered.
    ci_bca = paired_cluster_mean_ci(
        diffs, n_bootstrap=5_000, seed=20261214, alpha=0.05, method="bca", compute_sign_flip_p=True
    )
    assert ci_bca.method == "bca"
    assert ci_bca.ci_low < ci_bca.mean < ci_bca.ci_high
    assert ci_bca.ci_low != pytest.approx(ci_pct.ci_low, abs=1e-4) or ci_bca.ci_high != pytest.approx(
        ci_pct.ci_high, abs=1e-4
    )
    # Exact sign-flip for n=6 all strictly positive: only +all and -all tie -> 2 / 2^6 = 1/32.
    assert ci_bca.sign_flip_p_value == pytest.approx(2.0 / (2**6), abs=1e-12)

    # Studentized bootstrap (bootstrap-t) produces wider small-sample interval than percentile.
    small_normal = np.array([1.2, 2.4, 0.8, 3.1, 1.9, 2.7, 0.5, 2.2], dtype=float)
    pct_small = paired_cluster_mean_ci(
        small_normal, n_bootstrap=5_000, seed=20261214, method="percentile"
    )
    stud_small = paired_cluster_mean_ci(
        small_normal, n_bootstrap=5_000, seed=20261214, method="studentized"
    )
    assert stud_small.method == "studentized"
    assert stud_small.ci_low < stud_small.mean < stud_small.ci_high
    assert (stud_small.ci_high - stud_small.ci_low) > (pct_small.ci_high - pct_small.ci_low)

    # Exact symmetric zero-sum diffs -> p = 1.0; n > 14 uses deterministic Monte Carlo sign-flip.
    sym_ci = paired_cluster_mean_ci([-3.0, -1.0, 1.0, 3.0], compute_sign_flip_p=True)
    assert sym_ci.sign_flip_p_value == pytest.approx(1.0, abs=1e-12)

    large_pos = np.linspace(1.0, 4.0, 20)
    mc_a = paired_cluster_mean_ci(large_pos, n_bootstrap=2_000, seed=123, compute_sign_flip_p=True)
    mc_b = paired_cluster_mean_ci(large_pos, n_bootstrap=2_000, seed=123, compute_sign_flip_p=True)
    assert mc_a.sign_flip_p_value is not None
    assert mc_a.sign_flip_p_value == mc_b.sign_flip_p_value
    assert mc_a.sign_flip_p_value < 0.01

    # Single-cluster and constant-diff edge cases work cleanly across all methods.
    for method in ("percentile", "bca", "studentized"):
        single = paired_cluster_mean_ci([3.5], method=method, compute_sign_flip_p=True)
        assert (single.mean, single.ci_low, single.ci_high) == (3.5, 3.5, 3.5)
        assert (single.loo_min, single.loo_max) == (3.5, 3.5)
        assert single.sign_flip_p_value == pytest.approx(1.0, abs=1e-12)
        const = paired_cluster_mean_ci([2.0, 2.0, 2.0, 2.0], method=method)
        assert (const.ci_low, const.ci_high) == (2.0, 2.0)


def test_adjust_p_values_holm_step_down_and_validation() -> None:
    assert adjust_p_values_holm([]) == []
    # Matches R p.adjust(c(0.01, 0.04, 0.03, 0.005), method="holm") == c(0.03, 0.06, 0.06, 0.02)
    got = adjust_p_values_holm([0.01, 0.04, 0.03, 0.005])
    assert got == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)

    # Step-down monotonicity propagates across ties and clamps at 1.0.
    assert adjust_p_values_holm([0.02, 0.02, 0.05]) == pytest.approx([0.06, 0.06, 0.06], abs=1e-12)
    assert adjust_p_values_holm([0.4, 0.8]) == pytest.approx([0.8, 0.8], abs=1e-12)
    assert adjust_p_values_holm([0.6, 0.8]) == pytest.approx([1.0, 1.0], abs=1e-12)

    with pytest.raises(ValueError, match="finite and in"):
        adjust_p_values_holm([0.05, 1.2])
    with pytest.raises(ValueError, match="finite and in"):
        adjust_p_values_holm([-0.01])
