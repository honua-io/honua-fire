"""Tests for Stage 3 P1 discovery modules: regime, info_value, and failure_analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
