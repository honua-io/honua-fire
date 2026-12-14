"""Tests for causality/geospatial checks, domain placebos, and Studies E2 & E1."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from honua_fire.checks.causality import (
    FoldSpecification,
    SourceClockRecord,
    _resolve_boa_offset_applied_flag,
    check_landfire_ch_decimeter_scaling,
    check_modelled_latency_sensitivity,
    check_netcdf_bottomup_and_axes,
    check_per_fold_chronology_and_separation,
    check_s2_boa_offset_handling,
    check_source_clock,
    check_spatial_station_buffer,
    check_wind_grid_to_earth_rotation,
    harmonize_s2_boa_reflectance,
    needs_s2_boa_offset_subtraction,
    rotate_lcc_winds_to_earth,
)
from honua_fire.checks.placebos import (
    audit_whole_day_shuffle_continuity,
    evaluate_spatial_shift_from_predictions,
    evaluate_spatial_shift_localization,
    shuffle_whole_day_trajectories_continuous,
)
from honua_fire.contracts import (
    AvailabilityMode,
    CheckStatus,
    ClaimState,
    ContractMismatchError,
    EvidenceLevel,
)
from honua_fire.studies.e1_triage import (
    assert_e1_comparable,
    audit_e1_prerequisites,
    build_e1_contract,
    run_e1_triage,
)
from honua_fire.studies.e2_dfmc import (
    assert_e2_comparable,
    build_e2_contract,
    check_e2_claim_is_not_false_equivalence,
    run_e2_dfmc,
)

_FIRE_ARCHIVE_ENV = os.environ.get("FIRE_ARCHIVE", "").strip()
ARCHIVE_ROOT = Path(_FIRE_ARCHIVE_ENV).expanduser() if _FIRE_ARCHIVE_ENV else None
ARCHIVE_AVAILABLE = bool(
    ARCHIVE_ROOT is not None
    and (ARCHIVE_ROOT / "w5_decisive_tests" / "dfmc_hourly_weather" / "results.json").exists()
    and (
        ARCHIVE_ROOT
        / "w5_decisive_tests"
        / "damage_39fire_forward"
        / "data"
        / "per_fire_forward_n38.csv"
    ).exists()
)


# ---------------------------------------------------------------------------
# 1. Forecast vs Observation Timing & Availability Mode Checks
# ---------------------------------------------------------------------------


def test_forecast_valid_after_cutoff_allowed_when_issue_and_availability_precede_cutoff() -> None:
    cutoff = datetime(2025, 1, 8, 12, 0, tzinfo=UTC)
    fcst = SourceClockRecord(
        source_name="hrrr_f06",
        is_forecast=True,
        issue_time=datetime(2025, 1, 8, 10, 0, tzinfo=UTC),
        publication_time=datetime(2025, 1, 8, 10, 45, tzinfo=UTC),
        valid_time=datetime(2025, 1, 8, 16, 0, tzinfo=UTC),
        preprocessing_delay_minutes=15.0,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        retrieval_evidence="noaa_hrrr_s3_object_last_modified_verified",
    )
    res = check_source_clock(fcst, cutoff, require_operational=True)
    assert res.passed is True
    assert res.status == CheckStatus.PASS
    assert res.operational_claim_allowed is True
    assert res.violations == []


def test_clock_rejects_future_obs_delayed_pub_revised_obs_and_hindsight_selection() -> None:
    cutoff = datetime(2025, 1, 8, 12, 0, tzinfo=UTC)

    # Future observation
    future_obs = SourceClockRecord(
        source_name="raws_future",
        is_forecast=False,
        valid_time=datetime(2025, 1, 8, 13, 0, tzinfo=UTC),
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        retrieval_evidence="raws_archive",
    )
    r_fut = check_source_clock(future_obs, cutoff)
    assert r_fut.passed is False
    assert any("observation_valid_after_cutoff" in v for v in r_fut.violations)

    # Delayed publication of forecast issued before cutoff
    delayed_pub = SourceClockRecord(
        source_name="hrrr_delayed",
        is_forecast=True,
        issue_time=datetime(2025, 1, 8, 11, 0, tzinfo=UTC),
        publication_time=datetime(2025, 1, 8, 12, 30, tzinfo=UTC),
        valid_time=datetime(2025, 1, 8, 14, 0, tzinfo=UTC),
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        retrieval_evidence="s3_timestamp",
    )
    r_del = check_source_clock(delayed_pub, cutoff)
    assert r_del.passed is False
    assert any("delayed_publication_after_cutoff" in v for v in r_del.violations)

    # Revised observation after cutoff
    revised_obs = SourceClockRecord(
        source_name="gridmet_revised",
        is_forecast=False,
        valid_time=datetime(2025, 1, 7, 0, 0, tzinfo=UTC),
        publication_time=datetime(2025, 1, 8, 6, 0, tzinfo=UTC),
        revision_time=datetime(2025, 1, 15, 0, 0, tzinfo=UTC),
        is_revised=True,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        retrieval_evidence="gridmet_v2",
    )
    r_rev = check_source_clock(revised_obs, cutoff)
    assert r_rev.passed is False
    assert any("revised_observation_after_cutoff" in v for v in r_rev.violations)

    # Hindsight clear-scene selection
    hindsight = SourceClockRecord(
        source_name="s2_retro_clear",
        is_forecast=False,
        valid_time=datetime(2025, 1, 8, 10, 0, tzinfo=UTC),
        hindsight_selected=True,
        scene_selection_window_end=datetime(2025, 2, 1, 0, 0, tzinfo=UTC),
        availability_mode=AvailabilityMode.UNKNOWN,
    )
    r_hs = check_source_clock(hindsight, cutoff, require_operational=True)
    assert r_hs.passed is False
    assert any("hindsight_scene_selection" in v for v in r_hs.violations)
    assert any("unknown_availability_blocks_operational_claim" in v for v in r_hs.violations)


def test_modelled_latency_sensitivity_and_no_observed_availability_claim() -> None:
    cutoff = datetime(2025, 1, 8, 12, 0, tzinfo=UTC)
    rec = SourceClockRecord(
        source_name="hrrr_f01_modelled",
        is_forecast=True,
        issue_time=datetime(2025, 1, 8, 11, 0, tzinfo=UTC),
        valid_time=datetime(2025, 1, 8, 12, 0, tzinfo=UTC),
        availability_mode=AvailabilityMode.MODELLED_LATENCY,
        declared_latency_minutes=45.0,
    )
    sens = check_modelled_latency_sensitivity(rec, cutoff, extra_delays_minutes=(0.0, 30.0))
    assert sens["+0m"].passed is True
    assert sens["+0m"].operational_claim_allowed is False
    assert any("modelled_latency" in w for w in sens["+0m"].warnings)
    # Adding +30m slower delivery pushes 11:00 + 75m = 12:15 > 12:00 cutoff
    assert sens["+30m"].passed is False


# ---------------------------------------------------------------------------
# 2. Per-Fold Chronology, Min Prior Incidents & Spatial Buffer Checks
# ---------------------------------------------------------------------------


def test_per_fold_chronology_allows_rolling_origin_flags_camp_only_and_blocks_future_train() -> None:
    # Rolling-origin folds: fold_2 trains on 2020 even though fold_1 tested on 2020 -> valid!
    rolling_folds = [
        FoldSpecification(
            fold_id="fold_2020",
            train_years=(2018,),
            test_years=(2020,),
            train_incidents=("camp_2018",),
            test_incidents=("czu_2020", "glass_2020"),
        ),
        FoldSpecification(
            fold_id="fold_2021",
            train_years=(2018, 2020),
            test_years=(2021,),
            train_incidents=("camp_2018", "czu_2020", "glass_2020"),
            test_incidents=("caldor_2021", "dixie_2021"),
        ),
    ]
    audit = check_per_fold_chronology_and_separation(rolling_folds, min_prior_incidents=2)
    assert audit.passed is True
    assert audit.status == CheckStatus.PASS
    assert len(audit.low_prior_incident_warnings) == 1
    assert "camp_2018" in audit.low_prior_incident_warnings[0]

    # Future-year training leakage fails
    leaky_folds = [
        FoldSpecification(
            fold_id="leaky",
            train_years=(2018, 2024),
            test_years=(2021,),
            train_incidents=("camp_2018", "park_2024"),
            test_incidents=("caldor_2021",),
        )
    ]
    bad = check_per_fold_chronology_and_separation(leaky_folds)
    assert bad.passed is False
    assert bad.status == CheckStatus.FAIL
    assert any("max_train_year(2024)>=min_test_year(2021)" in v for v in bad.chronology_violations)

    # Complex overlap fails
    cpx_overlap = [
        FoldSpecification(
            fold_id="cpx",
            train_years=(2019,),
            test_years=(2020,),
            train_incidents=("a", "b"),
            test_incidents=("c",),
            train_complexes=("north_complex",),
            test_complexes=("north_complex",),
        )
    ]
    bad_cpx = check_per_fold_chronology_and_separation(cpx_overlap)
    assert bad_cpx.passed is False
    assert bad_cpx.complex_overlap_violations


def test_spatial_station_buffer_enforces_25km_threshold() -> None:
    test_st = [{"station_id": "TE1", "lat": 34.05, "lon": -118.50}]
    far_tr = [{"station_id": "TR_FAR", "lat": 34.50, "lon": -118.50}]  # ~50 km north
    near_tr = [{"station_id": "TR_NEAR", "lat": 34.10, "lon": -118.50}]  # ~5.6 km north

    ok = check_spatial_station_buffer(far_tr, test_st, min_buffer_km=25.0)
    assert ok.passed is True
    assert ok.observed_min_distance_km is not None and ok.observed_min_distance_km > 45.0

    bad = check_spatial_station_buffer(near_tr, test_st, min_buffer_km=25.0)
    assert bad.passed is False
    assert bad.n_violating_pairs == 1
    assert bad.violating_pairs[0]["train_station_id"] == "TR_NEAR"


# ---------------------------------------------------------------------------
# 3. Sentinel-2 BOA Offset, LANDFIRE CH/10, NetCDF Bottom-Up & Wind Rotation
# ---------------------------------------------------------------------------


def test_s2_boa_offset_flag_prevents_double_subtraction() -> None:
    item_applied = {
        "id": "S2A_MSIL2A_20250112T183741_N0511_R027_T11SLT",
        "properties": {
            "s2:processing_baseline": "05.11",
            "earthsearch:boa_offset_applied": True,
        },
    }
    item_raw_pb05 = {
        "id": "S2A_MSIL2A_20250112T183741_N0511_R027_T11SLT",
        "properties": {
            "s2:processing_baseline": "05.11",
            "earthsearch:boa_offset_applied": False,
        },
    }
    assert _resolve_boa_offset_applied_flag(None, item_applied) is True
    assert needs_s2_boa_offset_subtraction(stac_item=item_applied) is False
    assert needs_s2_boa_offset_subtraction(stac_item=item_raw_pb05) is True

    raw_px = np.array([[2500.0, 0.0], [1800.0, 3200.0]], dtype=np.float32)
    out_applied, aud_applied = harmonize_s2_boa_reflectance(raw_px, stac_item=item_applied)
    assert aud_applied.subtracted_offset is False
    np.testing.assert_allclose(out_applied, raw_px)

    out_sub, aud_sub = harmonize_s2_boa_reflectance(raw_px, stac_item=item_raw_pb05)
    assert aud_sub.subtracted_offset is True
    np.testing.assert_allclose(out_sub, np.array([[1500.0, 0.0], [800.0, 2200.0]], dtype=np.float32))

    # Double-subtraction check catches bug cleanly
    bad_chk = check_s2_boa_offset_handling(stac_item=item_applied, pipeline_subtracted_offset=True)
    assert bad_chk.status == CheckStatus.FAIL
    good_chk = check_s2_boa_offset_handling(stac_item=item_applied, pipeline_subtracted_offset=False)
    assert good_chk.status == CheckStatus.PASS


def test_landfire_ch_netcdf_bottomup_and_wind_rotation_checks() -> None:
    raw_ch = np.array([80.0, 120.0, 250.0, 0.0])
    good_lf = check_landfire_ch_decimeter_scaling(raw_ch, raw_ch / 10.0)
    assert good_lf.status == CheckStatus.PASS
    bad_lf = check_landfire_ch_decimeter_scaling(raw_ch, raw_ch)  # forgot / 10
    assert bad_lf.status == CheckStatus.FAIL

    lat = np.array([34.0, 34.5, 35.0])
    lon = np.array([-120.0, -119.5, -119.0])
    good_nc = check_netcdf_bottomup_and_axes(
        gdal_netcdf_bottomup="NO", lat=lat, lon=lon, require_lat_direction="ascending"
    )
    assert good_nc.status == CheckStatus.PASS
    bad_nc = check_netcdf_bottomup_and_axes(
        gdal_netcdf_bottomup="YES", lat=lat[::-1], lon=lon, require_lat_direction="ascending"
    )
    assert bad_nc.status == CheckStatus.FAIL

    u_g = np.array([5.0, -3.0])
    v_g = np.array([2.0, 8.0])
    lons = np.array([-118.5, -121.0])
    u_e, v_e, _ = rotate_lcc_winds_to_earth(u_g, v_g, lons)
    good_wind = check_wind_grid_to_earth_rotation(
        grid_projection="hrrr_lcc",
        wind_reference_frame="earth_relative",
        rotation_applied=True,
        u_grid=u_g,
        v_grid=v_g,
        u_earth=u_e,
        v_earth=v_e,
        lon_deg=lons,
    )
    assert good_wind.status == CheckStatus.PASS
    bad_wind = check_wind_grid_to_earth_rotation(
        grid_projection="hrrr_lcc",
        wind_reference_frame="earth_relative",
        rotation_applied=False,
        u_grid=u_g,
        v_grid=v_g,
        u_earth=u_g,
        v_earth=v_g,
        lon_deg=lons,
    )
    assert bad_wind.status == CheckStatus.FAIL


# ---------------------------------------------------------------------------
# 4. Whole-Day Continuous Shuffle Placebo & +100 m Spatial Shift Control
# ---------------------------------------------------------------------------


def test_whole_day_shuffle_preserves_diurnal_continuity_and_catches_hourly_fallback() -> None:
    t0 = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)
    n_days = 6
    times = [t0 + timedelta(hours=h) for h in range(n_days * 24)]
    hrs = np.arange(len(times), dtype=np.float64)
    day_offset = np.repeat(np.array([0.0, 5.0, -4.0, 8.0, -2.0, 3.0]), 24)
    lst = 20.0 + day_offset + 10.0 * np.sin(2.0 * np.pi * (hrs - 6.0) / 24.0)
    # Introduce realistic cloud gaps (NaNs)
    lst[[10, 11, 35, 62, 90]] = np.nan

    shuf1, donors1 = shuffle_whole_day_trajectories_continuous(times, -120.0, lst, seed=101)
    shuf2, donors2 = shuffle_whole_day_trajectories_continuous(times, -120.0, lst, seed=101)
    np.testing.assert_allclose(shuf1, shuf2, equal_nan=True)
    np.testing.assert_array_equal(donors1, donors2)
    assert np.array_equal(np.isfinite(lst), np.isfinite(shuf1))

    audit = audit_whole_day_shuffle_continuity(
        times_utc=times,
        station_ids=["ST1"] * len(times),
        raw_values=lst,
        shuffled_values=shuf1,
        donor_ids=donors1,
        lon_by_station={"ST1": -120.0},
        seed=101,
    )
    assert audit.passed is True
    assert audit.within_day_donor_switches == 0
    assert audit.exact_missingness_match is True

    # Negative control: broken hourly-fallback shuffle switching donors mid-day with step jumps
    broken_donors = donors1.copy()
    broken_shuf = shuf1.copy()
    for i in range(1, len(broken_shuf), 2):
        if np.isfinite(broken_shuf[i]):
            broken_donors[i] = (broken_donors[i] + 1) % n_days
            broken_shuf[i] += 10.0
    bad_audit = audit_whole_day_shuffle_continuity(
        times_utc=times,
        station_ids=["ST1"] * len(times),
        raw_values=lst,
        shuffled_values=broken_shuf,
        donor_ids=broken_donors,
        lon_by_station={"ST1": -120.0},
        seed=101,
    )
    assert bad_audit.passed is False
    assert bad_audit.within_day_donor_switches > 0


def test_spatial_shift_100m_passes_localized_model_and_fails_shortcut_model() -> None:
    real_scores = {f"fire_{i}": 0.96 for i in range(10)}
    collapsed = {f"fire_{i}": 0.78 for i in range(10)}
    shortcut = {f"fire_{i}": 0.95 for i in range(10)}

    ok = evaluate_spatial_shift_localization(
        arm_name="localized_model",
        real_incident_scores=real_scores,
        shifted_incident_scores=collapsed,
        real_within_100m_pair_acc=0.90,
        shifted_within_100m_pair_acc=0.54,
    )
    assert ok.passed is True
    assert ok.status == "PASS"

    bad = evaluate_spatial_shift_localization(
        arm_name="perimeter_shortcut",
        real_incident_scores=real_scores,
        shifted_incident_scores=shortcut,
        real_within_100m_pair_acc=0.90,
        shifted_within_100m_pair_acc=0.88,
    )
    assert bad.passed is False
    assert bad.status == "FAIL"

    # Also test row-level prediction wrapper
    rng = np.random.default_rng(7)
    incs = ["f1"] * 40 + ["f2"] * 40
    y = np.tile([0, 1], 40)
    r_pred = y * 3.0 + rng.normal(0, 0.5, size=80)
    s_pred = rng.normal(0, 1.0, size=80)
    row_res = evaluate_spatial_shift_from_predictions(
        arm_name="row_level",
        incident_ids=incs,
        y_binary=y,
        real_scores=r_pred,
        shifted_scores=s_pred,
    )
    assert row_res.passed is True


# ---------------------------------------------------------------------------
# 5. Self-Contained Offline Contract Substitution Rejections (No Archive Needed)
# ---------------------------------------------------------------------------


def test_e1_e2_contract_substitution_rejections_offline() -> None:
    eps15 = tuple(f"ep{i:02d}" for i in range(1, 16))
    eps8 = tuple(f"ep{i:02d}" for i in range(8, 16))
    e2_base = build_e2_contract(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_hrrr_base",
        episode_ids=eps15,
        truth_hash="h_e2_a",
        exclusions={"BVRC1": "spike"},
    )
    e2_variants = [
        build_e2_contract(
            protocol="protocol_b_forward_25km_n8",
            subset="all_episodes",
            hrrr_product="f00",
            learner="hgbr",
            aggregation="equal_episode",
            comparison="hrrr_plus_goes_vs_hrrr_base",
            episode_ids=eps8,
            truth_hash="h_e2_b",
            exclusions={"BVRC1": "spike"},
        ),
        build_e2_contract(
            protocol="protocol_a_loeo_n15",
            subset="coastal_lt35km",
            hrrr_product="f00",
            learner="hgbr",
            aggregation="equal_episode",
            comparison="hrrr_plus_goes_vs_hrrr_base",
            episode_ids=eps15[:12],
            truth_hash="h_e2_a",
            exclusions={"BVRC1": "spike"},
        ),
        build_e2_contract(
            protocol="protocol_a_loeo_n15",
            subset="all_episodes",
            hrrr_product="f01",
            learner="hgbr",
            aggregation="equal_episode",
            comparison="hrrr_plus_goes_vs_hrrr_base",
            episode_ids=eps15,
            truth_hash="h_e2_a",
            exclusions={"BVRC1": "spike"},
        ),
        build_e2_contract(
            protocol="protocol_a_loeo_n15",
            subset="all_episodes",
            hrrr_product="f00",
            learner="ridge",
            aggregation="equal_episode",
            comparison="hrrr_plus_goes_vs_hrrr_base",
            episode_ids=eps15,
            truth_hash="h_e2_a",
            exclusions={"BVRC1": "spike"},
        ),
        build_e2_contract(
            protocol="protocol_a_loeo_n15",
            subset="all_episodes",
            hrrr_product="f00",
            learner="hgbr",
            aggregation="pooled",
            comparison="hrrr_plus_goes_vs_hrrr_base",
            episode_ids=eps15,
            truth_hash="h_e2_a",
            exclusions={"BVRC1": "spike"},
        ),
        build_e2_contract(
            protocol="protocol_a_loeo_n15",
            subset="all_episodes",
            hrrr_product="f00",
            learner="hgbr",
            aggregation="equal_episode",
            comparison="hourly_hrrr_vs_daily_gridmet",
            episode_ids=eps15,
            truth_hash="h_e2_a",
            exclusions={"BVRC1": "spike"},
        ),
    ]
    for other in e2_variants:
        with pytest.raises(ContractMismatchError) as exc_info:
            e2_base.assert_comparable(other)
        assert exc_info.value.differences

    fires38 = tuple(f"fire_{i:02d}" for i in range(38))
    fires24 = fires38[:24]
    e1_base = build_e1_contract(
        cohort="forward_n38",
        regime="retrospective_clear_scene",
        comparator_id="legacy_320m_clay",
        candidate_id="clay_4x_plus_spectral",
        fire_keys=fires38,
        truth_hash="h_e1_38",
        exclusions={"County (2018)": "no_prior"},
    )
    e1_variants = [
        build_e1_contract(
            cohort="forward_n38",
            regime="retrospective_clear_scene",
            comparator_id="hgbc_boa_7band",
            candidate_id="clay_4x_plus_spectral",
            fire_keys=fires38,
            truth_hash="h_e1_38",
            exclusions={"County (2018)": "no_prior"},
        ),
        build_e1_contract(
            cohort="forward_2021_2025_n24",
            regime="retrospective_clear_scene",
            comparator_id="legacy_320m_clay",
            candidate_id="clay_4x_plus_spectral",
            fire_keys=fires24,
            truth_hash="h_e1_24",
            exclusions={"County (2018)": "no_prior"},
        ),
        build_e1_contract(
            cohort="forward_n38",
            regime="causal_day_30",
            comparator_id="legacy_320m_clay",
            candidate_id="clay_4x_plus_spectral",
            fire_keys=fires38,
            truth_hash="h_e1_38",
            exclusions={"County (2018)": "no_prior"},
        ),
    ]
    for other in e1_variants:
        with pytest.raises(ContractMismatchError) as exc_info:
            e1_base.assert_comparable(other)
        assert exc_info.value.differences

    e1_d3 = build_e1_contract(
        cohort="forward_n38",
        regime="causal_day_3",
        comparator_id="spectral_linear_py",
        candidate_id="clay_4x_plus_spectral_py",
        fire_keys=fires38,
        truth_hash="h_e1_38",
        exclusions={"County (2018)": "no_prior"},
    )
    e1_d30 = build_e1_contract(
        cohort="forward_n38",
        regime="causal_day_30",
        comparator_id="spectral_linear_py",
        candidate_id="clay_4x_plus_spectral_py",
        fire_keys=fires38,
        truth_hash="h_e1_38",
        exclusions={"County (2018)": "no_prior"},
    )
    with pytest.raises(ContractMismatchError) as exc_info:
        e1_d3.assert_comparable(e1_d30)
    assert exc_info.value.differences


# ---------------------------------------------------------------------------
# 6. Real Local Archive E2 Run & Negative-Control Substitution Rejections
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not ARCHIVE_AVAILABLE, reason="Set FIRE_ARCHIVE to run local California archive tests")
def test_e2_dfmc_real_archive_and_substitution_rejections() -> None:
    assert ARCHIVE_ROOT is not None
    report = run_e2_dfmc(ARCHIVE_ROOT, n_bootstrap=400, seed=20261213)

    # Reconciliation & sensor QC (BVRC1 excluded, PPEC1 stuck-zero wind flagged + sensitivity reported)
    rec = report.reconciliation
    assert rec.n_episodes == 15
    assert rec.n_stations_active == 121
    assert rec.n_station_hours == 17338
    assert rec.n_duplicate_station_timestamps == 0
    assert rec.all_timestamps_utc is True
    assert rec.bvrc1_excluded_in_archive is True
    assert rec.ppec1_stuck_zero_wind_detected is True
    assert rec.ppec1_wind_zero_fraction == pytest.approx(1.0)
    assert rec.landfire_ch_check.status == CheckStatus.PASS
    assert "f00_hgbr" in rec.ppec1_exclusion_sensitivity
    assert rec.ppec1_exclusion_sensitivity["n_ppec1_rows"] == 120

    # Whole-day shuffle continuity on real archived GOES trajectories
    assert report.placebo_continuity_audit is not None
    assert report.placebo_continuity_audit.passed is True
    assert report.placebo_continuity_audit.within_day_donor_switches == 0

    # Protocol B chronology & 25 km spatial buffer audit
    assert report.protocol_b_audit.n_target_episodes_all == 8
    assert report.protocol_b_audit.n_target_episodes_coastal == 6
    assert report.protocol_b_audit.chronology_audit.passed is True
    assert report.protocol_b_audit.all_folds_buffer_pass is True
    assert (
        report.protocol_b_audit.min_observed_buffer_km is not None
        and report.protocol_b_audit.min_observed_buffer_km >= 25.0
    )

    # Protocol A L2 numbers match archived evidence
    a_f00_hgbr_pool = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="pooled",
        comparison="hourly_hrrr_vs_daily_gridmet",
    )
    assert a_f00_hgbr_pool.evidence_level == EvidenceLevel.L2_METRIC_REPLAY
    assert a_f00_hgbr_pool.baseline_rmse == pytest.approx(3.8318, abs=1e-3)
    assert a_f00_hgbr_pool.candidate_rmse == pytest.approx(2.7269, abs=1e-3)
    assert a_f00_hgbr_pool.relative_reduction_pct == pytest.approx(28.835, abs=0.2)
    assert a_f00_hgbr_pool.claim.state == ClaimState.SUPERIOR

    a_f00_hgbr_eq = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hourly_hrrr_vs_daily_gridmet",
    )
    assert a_f00_hgbr_eq.baseline_rmse == pytest.approx(3.2053, abs=1e-3)
    assert a_f00_hgbr_eq.candidate_rmse == pytest.approx(2.3352, abs=1e-3)

    # GOES vs HRRR baseline in f00 HGBR crosses zero -> INCONCLUSIVE (never PRACTICALLY_EQUIVALENT)
    a_f00_goes_eq = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_hrrr_base",
    )
    assert a_f00_goes_eq.delta_rmse == pytest.approx(0.0018, abs=2e-3)
    assert a_f00_goes_eq.claim.state == ClaimState.INCONCLUSIVE
    assert check_e2_claim_is_not_false_equivalence(a_f00_goes_eq) is True

    # Placebo comparisons are reported separately
    a_f00_placebo = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_wholeday_placebo",
    )
    assert a_f00_placebo.is_placebo is True

    # Protocol B f00 HGBR is capped at L1_INTEGRITY historical summary -> INSUFFICIENT_EVIDENCE
    # (Plan v4 Sec 2/4/8: results.json alone never emits SUPERIOR/INCONCLUSIVE skill claims)
    b_f00_goes_eq = report.get_comparison(
        protocol="protocol_b_forward_25km_n8",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_hrrr_base",
    )
    assert b_f00_goes_eq.evidence_level == EvidenceLevel.L1_INTEGRITY
    assert b_f00_goes_eq.delta_rmse == pytest.approx(0.0555, abs=2e-3)
    assert b_f00_goes_eq.claim.state == ClaimState.INSUFFICIENT_EVIDENCE
    assert "protocol_b_row_level_predictions_not_archived_L1_summary_only" in b_f00_goes_eq.claim.blocking_reasons

    b_f00_hrrr_vs_gridmet = report.get_comparison(
        protocol="protocol_b_forward_25km_n8",
        subset="all_episodes",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="pooled",
        comparison="hourly_hrrr_vs_daily_gridmet",
    )
    assert b_f00_hrrr_vs_gridmet.evidence_level == EvidenceLevel.L1_INTEGRITY
    assert b_f00_hrrr_vs_gridmet.claim.state == ClaimState.INSUFFICIENT_EVIDENCE

    # Negative controls: reject protocol, aggregation, product, learner, subset, and comparator substitutions!
    a_f01_goes_eq = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f01",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_hrrr_base",
    )
    a_f00_ridge_eq = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="all_episodes",
        hrrr_product="f00",
        learner="ridge",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_hrrr_base",
    )
    a_f00_coastal_eq = report.get_comparison(
        protocol="protocol_a_loeo_n15",
        subset="coastal_lt35km",
        hrrr_product="f00",
        learner="hgbr",
        aggregation="equal_episode",
        comparison="hrrr_plus_goes_vs_hrrr_base",
    )

    for bad_other in (
        b_f00_goes_eq,       # Protocol A vs B
        a_f00_hgbr_pool,     # equal_episode vs pooled AND comparator swap
        a_f00_hgbr_eq,       # comparator swap (Daily GridMET vs HRRR Base)
        a_f01_goes_eq,       # f00 vs f01
        a_f00_ridge_eq,      # HGBR vs Ridge
        a_f00_coastal_eq,    # all vs coastal subset
    ):
        with pytest.raises(ContractMismatchError) as exc_info:
            assert_e2_comparable(a_f00_goes_eq, bad_other)
        assert exc_info.value.differences


# ---------------------------------------------------------------------------
# 7. Real Local Archive E1 Run, Comparator Identity, Missing Evidence & Rejections
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not ARCHIVE_AVAILABLE, reason="Set FIRE_ARCHIVE to run local California archive tests")
def test_e1_triage_real_archive_comparator_identity_and_rejections() -> None:
    assert ARCHIVE_ROOT is not None
    report = run_e1_triage(ARCHIVE_ROOT, n_bootstrap=500, seed=20261213)

    # 39 vs 38 target reconciliation + Camp-2018-only fold warning
    rec = report.reconciliation
    assert rec.n_targets_total == 39
    assert rec.n_targets_forward_eligible == 38
    assert rec.n_targets_2021_2025 == 24
    assert rec.n_targets_2019_2020_camp_only == 14
    assert "County (2018)" in rec.excluded_from_forward
    assert rec.distinct_oak_incidents_verified is True
    assert rec.forward_chronology_audit.passed is True
    assert len(rec.forward_chronology_audit.low_prior_incident_warnings) == 2  # 2019 and 2020 folds
    assert rec.unrestricted_chronology_audit.passed is False

    # Recompute all 3 retrospective comparator rows from per_fire_forward_n38.csv (Plan v4 Section 3 E1)
    vs_leg_clay = report.get_comparator(
        cohort="forward_n38",
        regime="retrospective_clear_scene",
        candidate_arm="clay_4x_plus_spectral",
        comparator_arm="legacy_320m_clay",
    )
    vs_leg_noclay = report.get_comparator(
        cohort="forward_n38",
        regime="retrospective_clear_scene",
        candidate_arm="clay_4x_plus_spectral",
        comparator_arm="legacy_terrain_no_clay",
    )
    vs_hgbc7 = report.get_comparator(
        cohort="forward_n38",
        regime="retrospective_clear_scene",
        candidate_arm="clay_4x_plus_spectral",
        comparator_arm="hgbc_boa_7band",
    )

    assert vs_leg_clay.mean_paired_auroc_diff == pytest.approx(0.0033, abs=1e-4)
    assert vs_leg_clay.additional_destroyed_in_budget == pytest.approx(66.0, abs=0.5)
    assert vs_leg_clay.claim.state == ClaimState.INCONCLUSIVE

    assert vs_leg_noclay.mean_paired_auroc_diff == pytest.approx(0.0030, abs=1e-4)
    assert vs_leg_noclay.additional_destroyed_in_budget == pytest.approx(62.0, abs=0.5)
    assert vs_leg_noclay.claim.state == ClaimState.INCONCLUSIVE

    assert vs_hgbc7.mean_paired_auroc_diff == pytest.approx(0.0068, abs=1e-4)
    assert vs_hgbc7.additional_destroyed_in_budget == pytest.approx(68.0, abs=0.5)
    assert vs_hgbc7.contract.decision.minimum_meaningful_effect == pytest.approx(0.01)
    assert "retrospective sensitivity choice" in str(
        vs_hgbc7.contract.decision.thresholds.get("minimum_meaningful_effect_basis", "")
    )
    assert vs_hgbc7.claim.decision_threshold == pytest.approx(0.01)
    assert vs_hgbc7.directional_ci_low_gt_zero is True
    assert vs_hgbc7.claim.state == ClaimState.INCONCLUSIVE

    # Causal Day +3/+7/+14/+30 arms strictly preserve directional decision_threshold=0.0 from contract.
    for day in (3, 7, 14, 30):
        causal_comp = report.get_comparator(
            cohort="forward_n38",
            regime=f"causal_day_{day}",
            candidate_arm="clay_4x_plus_spectral_py",
            comparator_arm="spectral_linear_py",
        )
        assert causal_comp.contract.decision.minimum_meaningful_effect == pytest.approx(0.0)
        assert causal_comp.claim.decision_threshold == pytest.approx(0.0)

    # 24-fire 2021-2025 subset is a separate contract with distinct effect (+0.0017 / +16 D -> INCONCLUSIVE)
    vs_hgbc7_n24 = report.get_comparator(
        cohort="forward_2021_2025_n24",
        regime="retrospective_clear_scene",
        candidate_arm="clay_4x_plus_spectral",
        comparator_arm="hgbc_boa_7band",
    )
    assert vs_hgbc7_n24.n_fires == 24
    assert vs_hgbc7_n24.mean_paired_auroc_diff == pytest.approx(0.0017, abs=1e-4)
    assert vs_hgbc7_n24.additional_destroyed_in_budget == pytest.approx(16.0, abs=0.5)
    assert vs_hgbc7_n24.claim.state == ClaimState.INCONCLUSIVE

    # Destroyed found, missed, partial, and unscored (195 Inaccessible) + CSV/Parquet parity
    clay_sum = report.retrospective_arms_n38["clay_4x_plus_spectral"]
    assert clay_sum.total_structures == 20314
    assert clay_sum.total_destroyed == 6411
    assert clay_sum.inaccessible_unscored == 195
    assert clay_sum.nonfinite_prediction_unscored == 0
    assert clay_sum.destroyed_found == pytest.approx(3188.0, abs=1.0)
    assert clay_sum.destroyed_missed == pytest.approx(6411.0 - 3188.0, abs=1.0)
    assert clay_sum.csv_parquet_auroc_max_diff is not None and clay_sum.csv_parquet_auroc_max_diff < 1e-4

    # Missing data/causal_chips/ -> explicitly INSUFFICIENT_EVIDENCE, retrospective substitution blocked!
    causal_chip_audits = [a for a in report.prerequisite_audits if a.arm_name == "cnn_3x3_py"]
    assert len(causal_chip_audits) == 4
    for item in causal_chip_audits:
        assert item.prerequisites_met is False
        assert item.retrospective_substitution_blocked is True
        assert item.claim.state == ClaimState.INSUFFICIENT_EVIDENCE
        assert any("missing_causal_chips_directory" in m for m in item.missing_prerequisites)

    # Omitted Clay feature vectors: preserves L2 metric replay while blocking Clay refitting!
    no_vec_audits = audit_e1_prerequisites(ARCHIVE_ROOT, clay_vectors_available=False)
    retro_clay_refit = [
        a for a in no_vec_audits if a.regime == "retrospective_clear_scene" and a.arm_name == "clay_4x_plus_spectral"
    ][0]
    assert retro_clay_refit.achieved_evidence_level == EvidenceLevel.L2_METRIC_REPLAY
    assert retro_clay_refit.refit_available is False
    assert retro_clay_refit.claim.state == ClaimState.INSUFFICIENT_EVIDENCE

    # +100 m localization shift passes across all audited arms
    assert len(report.shift100_localization) == 6
    assert all(r.passed for r in report.shift100_localization.values())

    # Negative controls: reject swapped comparators, changed cohorts, retrospective vs causal, and mixed cutoffs!
    day3 = report.get_comparator(
        cohort="forward_n38",
        regime="causal_day_3",
        candidate_arm="clay_4x_plus_spectral_py",
        comparator_arm="spectral_linear_py",
    )
    day30 = report.get_comparator(
        cohort="forward_n38",
        regime="causal_day_30",
        candidate_arm="clay_4x_plus_spectral_py",
        comparator_arm="spectral_linear_py",
    )

    for left, right in (
        (vs_leg_clay, vs_leg_noclay),   # swapped comparators
        (vs_leg_clay, vs_hgbc7),        # swapped comparators
        (vs_hgbc7, vs_hgbc7_n24),       # changed cohort (38 vs 24 fires)
        (vs_leg_clay, day30),           # retrospective top-20% vs operational causal top-100
        (day3, day30),                  # mixed day cutoffs (+3 vs +30)
    ):
        with pytest.raises(ContractMismatchError) as exc_info:
            assert_e1_comparable(left, right)
        assert exc_info.value.differences
