"""Tests for reference fire-weather and fuel-moisture physics formulas (rule R10)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from honua_fire.physics.fwi import (
    DC_DAY_LENGTH_FACTOR,
    DMC_DAY_LENGTH,
    buildup_index,
    daily_severity_rating,
    drought_code,
    duff_moisture_code,
    fine_fuel_moisture_code,
    fire_weather_index,
    initial_spread_index,
)
from honua_fire.physics.humidity import (
    relative_humidity_pct,
    saturation_vapour_pressure_hpa,
    vapour_pressure_deficit_hpa,
)
from honua_fire.physics.moisture import (
    emc_drying_pct,
    emc_simard_pct,
    emc_wetting_pct,
    moisture_after_pct,
)

TOL = 1e-12


def test_humidity_formulas_worked_by_hand_and_dewpoint_refusal() -> None:
    """R10: humidity functions match hand arithmetic at two values and refuse dewpoint above air."""
    # Saturation vapour pressure: AEKR e_s(t) = 6.1094 * exp(17.625 * t / (243.04 + t))
    # At t = 0: exponent is 0 -> e_s(0) = 6.1094
    es_0 = saturation_vapour_pressure_hpa(0.0)
    assert type(es_0) is float
    assert es_0 == pytest.approx(6.1094, rel=TOL, abs=TOL)
    # At t = 25: 17.625 * 25 / (243.04 + 25) = 440.625 / 268.04
    want_es_25 = 6.1094 * math.exp(440.625 / 268.04)
    assert saturation_vapour_pressure_hpa(25.0) == pytest.approx(want_es_25, rel=TOL, abs=TOL)

    # Relative humidity: 100 * e_s(td) / e_s(t)
    # Equal temperatures: ratio is 1 -> 100.0
    rh_sat = relative_humidity_pct(18, 18)
    assert type(rh_sat) is float
    assert rh_sat == pytest.approx(100.0, rel=TOL, abs=TOL)
    # t = 25, td = 12: e_s(12) = 6.1094 * exp(17.625 * 12 / 255.04)
    want_es_12 = 6.1094 * math.exp(211.5 / 255.04)
    want_rh = 100.0 * want_es_12 / want_es_25
    assert relative_humidity_pct(25.0, 12.0) == pytest.approx(want_rh, rel=TOL, abs=TOL)

    # Dewpoint above air temperature refused (even by one ulp)
    with pytest.raises(ValueError):
        relative_humidity_pct(15.0, 15.1)
    with pytest.raises(ValueError):
        relative_humidity_pct(15.0, math.nextafter(15.0, math.inf))

    # Vapour pressure deficit: e_s(t) * (1 - rh / 100)
    # At t = 25, rh = 40: e_s(25) * 0.6
    vpd_25_40 = vapour_pressure_deficit_hpa(25.0, 40.0)
    assert type(vpd_25_40) is float
    assert vpd_25_40 == pytest.approx(want_es_25 * 0.6, rel=TOL, abs=TOL)
    # At t = 0, rh = 100: 6.1094 * 0 = 0.0
    vpd_zero = vapour_pressure_deficit_hpa(0, 100)
    assert type(vpd_zero) is float
    assert vpd_zero == pytest.approx(0.0, rel=TOL, abs=TOL)
    # At t = 0, rh = 0: 6.1094 * 1 = 6.1094
    assert vapour_pressure_deficit_hpa(0.0, 0.0) == pytest.approx(6.1094, rel=TOL, abs=TOL)


def test_moisture_simard_bands_and_limits_at_ten_and_fifty() -> None:
    """R10: emc_simard_pct matches hand arithmetic across all three bands and both limits."""
    # Band 1 (h < 10): 0.03229 + 0.281073 * h - 0.000578 * t * h
    # At t = 80, h = 6: 0.03229 + 1.686438 - 0.27744 = 1.441288
    assert emc_simard_pct(80.0, 6.0) == pytest.approx(1.441288, rel=TOL, abs=TOL)
    # Just below 10 (h = 9.99, t = 60): 0.03229 + 2.80791927 - 0.3464532 = 2.49375607
    assert emc_simard_pct(60.0, 9.99) == pytest.approx(2.49375607, rel=TOL, abs=TOL)

    # Band 2 (10 <= h < 50): 2.22749 + 0.160107 * h - 0.014784 * t
    # At limit h = 10, t = 60: 2.22749 + 1.60107 - 0.88704 = 2.94152
    assert emc_simard_pct(60.0, 10.0) == pytest.approx(2.94152, rel=TOL, abs=TOL)
    # Mid band (h = 25, t = 50): 2.22749 + 4.002675 - 0.7392 = 5.490965
    assert emc_simard_pct(50.0, 25.0) == pytest.approx(5.490965, rel=TOL, abs=TOL)
    # Just below 50 (h = 49.99, t = 60): 2.22749 + 8.00374893 - 0.88704 = 9.34419893
    assert emc_simard_pct(60.0, 49.99) == pytest.approx(9.34419893, rel=TOL, abs=TOL)

    # Band 3 (h >= 50): 21.0606 + 0.005565 * h^2 - 0.00035 * h * t - 0.483199 * h
    # At limit h = 50, t = 60: 21.0606 + 13.9125 - 1.05 - 24.15995 = 9.76315
    assert emc_simard_pct(60.0, 50.0) == pytest.approx(9.76315, rel=TOL, abs=TOL)
    # Higher humidity (h = 90, t = 32): 21.0606 + 45.0765 - 1.008 - 43.48791 = 21.64119
    assert emc_simard_pct(32.0, 90.0) == pytest.approx(21.64119, rel=TOL, abs=TOL)


def test_moisture_fwi_equilibria_and_timelag_step() -> None:
    """R10: drying/wetting equilibria with zero and non-zero temp terms and time-lag steps."""
    # Temperature term is 0 at temp_c = 21.1:
    # Ed(21.1, 40) = 0.942 * 40^0.679 + 11 * exp(-6)
    want_ed_zero = 0.942 * (40.0**0.679) + 11.0 * math.exp(-6.0)
    assert emc_drying_pct(21.1, 40.0) == pytest.approx(want_ed_zero, rel=TOL, abs=TOL)
    # Ew(21.1, 40) = 0.618 * 40^0.753 + 10 * exp(-6)
    want_ew_zero = 0.618 * (40.0**0.753) + 10.0 * math.exp(-6.0)
    assert emc_wetting_pct(21.1, 40.0) == pytest.approx(want_ew_zero, rel=TOL, abs=TOL)

    # Non-zero temperature term at temp_c = 11.1 (21.1 - 11.1 = 10.0), rh_pct = 40:
    # temp term = 0.18 * 10.0 * (1 - exp(-4.6)) = 1.8 * (1 - exp(-4.6))
    t_term = 1.8 * (1.0 - math.exp(-4.6))
    assert emc_drying_pct(11.1, 40.0) == pytest.approx(want_ed_zero + t_term, rel=TOL, abs=TOL)
    assert emc_wetting_pct(11.1, 40.0) == pytest.approx(want_ew_zero + t_term, rel=TOL, abs=TOL)

    # moisture_after_pct: E + (m0 - E) * exp(-hours / timelag_hours)
    # Zero hours -> returns start_pct exactly
    assert moisture_after_pct(24.0, 9.0, 0.0, 10.0) == pytest.approx(24.0, rel=TOL, abs=TOL)
    # One time lag -> E + (m0 - E) / e = 9 + 15 * exp(-1)
    assert moisture_after_pct(24.0, 9.0, 10.0, 10.0) == pytest.approx(
        9.0 + 15.0 * math.exp(-1.0), rel=TOL, abs=TOL
    )
    # Start equals equilibrium -> stays at equilibrium for any duration
    assert moisture_after_pct(14.5, 14.5, 250.0, 10.0) == pytest.approx(14.5, rel=TOL, abs=TOL)


def test_ffmc_dry_wet_and_all_branches_worked_step_by_step() -> None:
    """R10: FFMC matches step-by-step arithmetic for dry, wet, rain thresholds, cap, and bands."""
    # 1. Dry day (drying branch, mo > Ed, rain <= 0.5):
    # previous=85, T=20, H=40, W=15, rain=0.5 (rain step skipped at 0.5)
    mo = 147.2 * (101.0 - 85.0) / (59.5 + 85.0)
    ed = 0.942 * (40.0**0.679) + 11.0 * math.exp(-6.0) + 0.18 * 1.1 * (1.0 - math.exp(-4.6))
    assert mo > ed
    k0 = 0.424 * (1.0 - 0.4**1.7) + 0.0694 * math.sqrt(15.0) * (1.0 - 0.4**8)
    kd = k0 * 0.581 * math.exp(0.0365 * 20.0)
    m_dry = ed + (mo - ed) * (10.0 ** (-kd))
    want_dry = 59.5 * (250.0 - m_dry) / (147.2 + m_dry)
    assert fine_fuel_moisture_code(85.0, 20.0, 40.0, 15.0, 0.5) == pytest.approx(
        want_dry, rel=TOL, abs=TOL
    )
    assert fine_fuel_moisture_code(85.0, 20.0, 40.0, 15.0, 0.0) == pytest.approx(
        want_dry, rel=TOL, abs=TOL
    )

    # Rain just above 0.5 (rain=0.6) enters rain step and gives a lower FFMC
    rf_s = 0.1
    mr_s = mo + 42.5 * rf_s * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf_s))
    m_s = ed + (mr_s - ed) * (10.0 ** (-kd))
    want_s = 59.5 * (250.0 - m_s) / (147.2 + m_s)
    assert fine_fuel_moisture_code(85.0, 20.0, 40.0, 15.0, 0.6) == pytest.approx(
        want_s, rel=TOL, abs=TOL
    )
    assert want_s < want_dry

    # 2. Wet day with mo <= 150 before rain (previous=20 -> mo=149.9723 <= 150), rain=4.0:
    mo_le = 147.2 * (101.0 - 20.0) / (59.5 + 20.0)
    assert mo_le <= 150.0
    rf_w = 3.5
    mr_le = mo_le + 42.5 * rf_w * math.exp(-100.0 / (251.0 - mo_le)) * (
        1.0 - math.exp(-6.93 / rf_w)
    )
    assert mr_le < 250.0
    ed_w = 0.942 * (70.0**0.679) + 11.0 * math.exp(-3.0) + 0.18 * 9.1 * (1.0 - math.exp(-8.05))
    k0_w = 0.424 * (1.0 - 0.7**1.7) + 0.0694 * math.sqrt(10.0) * (1.0 - 0.7**8)
    kd_w = k0_w * 0.581 * math.exp(0.0365 * 12.0)
    m_le = ed_w + (mr_le - ed_w) * (10.0 ** (-kd_w))
    want_le = 59.5 * (250.0 - m_le) / (147.2 + m_le)
    assert fine_fuel_moisture_code(20.0, 12.0, 70.0, 10.0, 4.0) == pytest.approx(
        want_le, rel=TOL, abs=TOL
    )

    # 3. Wet day with mo > 150 before rain (previous=15 -> mo=169.922 > 150), rain=2.5 (below cap):
    mo_gt = 147.2 * (101.0 - 15.0) / (59.5 + 15.0)
    assert mo_gt > 150.0
    rf_gt = 2.0
    mr_gt = (
        mo_gt
        + 42.5 * rf_gt * math.exp(-100.0 / (251.0 - mo_gt)) * (1.0 - math.exp(-6.93 / rf_gt))
        + 0.0015 * ((mo_gt - 150.0) ** 2) * math.sqrt(rf_gt)
    )
    assert mr_gt < 250.0
    m_gt = ed_w + (mr_gt - ed_w) * (10.0 ** (-kd_w))
    want_gt = 59.5 * (250.0 - m_gt) / (147.2 + m_gt)
    assert fine_fuel_moisture_code(15.0, 12.0, 70.0, 10.0, 2.5) == pytest.approx(
        want_gt, rel=TOL, abs=TOL
    )

    # 4. Moisture capped at 250 after heavy rain (previous=5, rain=40 -> raw mr > 250 -> 250):
    mo_cap = 147.2 * (101.0 - 5.0) / (59.5 + 5.0)
    rf_cap = 39.5
    raw_mr_cap = (
        mo_cap
        + 42.5 * rf_cap * math.exp(-100.0 / (251.0 - mo_cap)) * (1.0 - math.exp(-6.93 / rf_cap))
        + 0.0015 * ((mo_cap - 150.0) ** 2) * math.sqrt(rf_cap)
    )
    assert raw_mr_cap > 250.0
    m_cap = ed_w + (250.0 - ed_w) * (10.0 ** (-kd_w))
    want_cap = 59.5 * (250.0 - m_cap) / (147.2 + m_cap)
    assert fine_fuel_moisture_code(5.0, 12.0, 70.0, 10.0, 40.0) == pytest.approx(
        want_cap, rel=TOL, abs=TOL
    )

    # 5. Wetting branch (mo < Ew): previous=95 -> mo=5.7165; T=15, H=80, W=12, rain=0
    mo_wet = 147.2 * 6.0 / 154.5
    ew = 0.618 * (80.0**0.753) + 10.0 * math.exp(-2.0) + 0.18 * 6.1 * (1.0 - math.exp(-9.2))
    assert mo_wet < ew
    kl = 0.424 * (1.0 - 0.2**1.7) + 0.0694 * math.sqrt(12.0) * (1.0 - 0.2**8)
    kw = kl * 0.581 * math.exp(0.0365 * 15.0)
    m_wet = ew - (ew - mo_wet) * (10.0 ** (-kw))
    want_wet = 59.5 * (250.0 - m_wet) / (147.2 + m_wet)
    assert fine_fuel_moisture_code(95.0, 15.0, 80.0, 12.0, 0.0) == pytest.approx(
        want_wet, rel=TOL, abs=TOL
    )

    # 6. No-change band (Ew <= mo <= Ed): previous=88 -> mo=12.97, T=20, H=50 -> Ew=12.0, Ed=13.7
    mo_mid = 147.2 * (101.0 - 88.0) / (59.5 + 88.0)
    assert emc_wetting_pct(20.0, 50.0) <= mo_mid <= emc_drying_pct(20.0, 50.0)
    want_mid = 59.5 * (250.0 - mo_mid) / (147.2 + mo_mid)
    assert fine_fuel_moisture_code(88.0, 20.0, 50.0, 20.0, 0.0) == pytest.approx(
        want_mid, rel=TOL, abs=TOL
    )

    # 7. Output clamped to 101 after equation 10 (previous=101, T=21.1, H=0, W=0, rain=0)
    assert fine_fuel_moisture_code(101.0, 21.1, 0.0, 0.0, 0.0) == 101.0


def test_dmc_dry_wet_b_ranges_temp_floor_pr_floor_and_months() -> None:
    """R10: DMC matches hand arithmetic for dry/wet days, all b ranges, floors, and months."""
    # 1. Dry day (rain=1.5 skipped): previous=20, T=18, H=45, rain=1.5, month=7 (Le=12.4)
    k_dry = 1.894 * (18.0 + 1.1) * (100.0 - 45.0) * 12.4 * 1e-6
    want_dry = 20.0 + 100.0 * k_dry
    assert duff_moisture_code(20.0, 18.0, 45.0, 1.5, 7) == pytest.approx(want_dry, rel=TOL, abs=TOL)
    assert duff_moisture_code(20.0, 18.0, 45.0, 0.0, 7) == pytest.approx(want_dry, rel=TOL, abs=TOL)

    # Rain just above 1.5 (rain=1.6) enters rain step and gives lower DMC
    assert duff_moisture_code(20.0, 18.0, 45.0, 1.6, 7) < want_dry

    # 2. Wet days across all three ranges of b (with exact boundaries at 33 and 65):
    # Range 1: po <= 33 (po = 33.0), T=18, H=45, rain=10.0, month=7
    re = 0.92 * 10.0 - 1.27
    mo_33 = 20.0 + 280.0 / math.exp(0.023 * 33.0)
    b_33 = 100.0 / (0.5 + 0.3 * 33.0)
    mr_33 = mo_33 + 1000.0 * re / (48.77 + b_33 * re)
    pr_33 = 43.43 * (5.6348 - math.log(mr_33 - 20.0))
    assert pr_33 > 0.0
    assert duff_moisture_code(33.0, 18.0, 45.0, 10.0, 7) == pytest.approx(
        pr_33 + 100.0 * k_dry, rel=TOL, abs=TOL
    )

    # Range 2: 33 < po <= 65 (po = 33.5 and boundary po = 65.0)
    for po_mid in (33.5, 65.0):
        mo_m = 20.0 + 280.0 / math.exp(0.023 * po_mid)
        b_m = 14.0 - 1.3 * math.log(po_mid)
        mr_m = mo_m + 1000.0 * re / (48.77 + b_m * re)
        pr_m = 43.43 * (5.6348 - math.log(mr_m - 20.0))
        assert duff_moisture_code(po_mid, 18.0, 45.0, 10.0, 7) == pytest.approx(
            pr_m + 100.0 * k_dry, rel=TOL, abs=TOL
        )

    # Range 3: po > 65 (po = 65.5 and po = 90.0)
    for po_hi in (65.5, 90.0):
        mo_h = 20.0 + 280.0 / math.exp(0.023 * po_hi)
        b_h = 6.2 * math.log(po_hi) - 17.2
        mr_h = mo_h + 1000.0 * re / (48.77 + b_h * re)
        pr_h = 43.43 * (5.6348 - math.log(mr_h - 20.0))
        assert duff_moisture_code(po_hi, 18.0, 45.0, 10.0, 7) == pytest.approx(
            pr_h + 100.0 * k_dry, rel=TOL, abs=TOL
        )

    # 3. Negative Pr raised to 0: previous=1, rain=40 -> raw Pr < 0 -> 0 + 100 * k_dry
    re_neg = 0.92 * 40.0 - 1.27
    mo_neg = 20.0 + 280.0 / math.exp(0.023 * 1.0)
    b_neg = 100.0 / (0.5 + 0.3 * 1.0)
    mr_neg = mo_neg + 1000.0 * re_neg / (48.77 + b_neg * re_neg)
    assert 43.43 * (5.6348 - math.log(mr_neg - 20.0)) < 0.0
    assert duff_moisture_code(1.0, 18.0, 45.0, 40.0, 7) == pytest.approx(
        100.0 * k_dry, rel=TOL, abs=TOL
    )

    # 4. Temperature below -1.1 counts as -1.1 -> K = 0 -> unchanged on dry day
    assert duff_moisture_code(25.0, -1.1, 30.0, 0.0, 6) == pytest.approx(25.0, rel=TOL, abs=TOL)
    assert duff_moisture_code(25.0, -10.0, 30.0, 0.0, 6) == pytest.approx(25.0, rel=TOL, abs=TOL)
    assert duff_moisture_code(25.0, -1.0, 30.0, 0.0, 6) > 25.0

    # 5. Every month uses its exact Table 1 day length
    table_1 = (6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0)
    assert DMC_DAY_LENGTH == table_1
    for month, le in enumerate(table_1, start=1):
        want_m = 10.0 + 1.894 * 21.1 * 50.0 * le * 1e-4
        assert duff_moisture_code(10.0, 20.0, 50.0, 0.0, month) == pytest.approx(
            want_m, rel=TOL, abs=TOL
        )


def test_dc_dry_wet_rain_threshold_floors_and_months() -> None:
    """R10: DC matches hand arithmetic for dry/wet days, rain threshold, T/V/Dr floors, months."""
    # 1. Dry day (rain=2.8 skipped): previous=120, T=22, rain=2.8, month=8 (Lf=5.0)
    # V = 0.36 * (22 + 2.8) + 5.0 = 8.928 + 5.0 = 13.928 -> D = 120 + 6.964 = 126.964
    assert drought_code(120.0, 22.0, 2.8, 8) == pytest.approx(126.964, rel=TOL, abs=TOL)
    assert drought_code(120.0, 22.0, 0.0, 8) == pytest.approx(126.964, rel=TOL, abs=TOL)

    # Rain just above 2.8 (rain=2.9) enters rain step and gives lower DC
    assert drought_code(120.0, 22.0, 2.9, 8) < 126.964

    # 2. Wet day with positive Dr: previous=250, T=22, rain=25.0, month=8
    rd = 0.83 * 25.0 - 1.27
    qo = 800.0 * math.exp(-250.0 / 400.0)
    qr = qo + 3.937 * rd
    dr = 400.0 * math.log(800.0 / qr)
    assert dr > 0.0
    assert drought_code(250.0, 22.0, 25.0, 8) == pytest.approx(dr + 6.964, rel=TOL, abs=TOL)

    # 3. Negative Dr raised to 0: previous=15, rain=80 -> raw Dr < 0 -> 0 + 0.5 * V
    rd_neg = 0.83 * 80.0 - 1.27
    qr_neg = 800.0 * math.exp(-15.0 / 400.0) + 3.937 * rd_neg
    assert 400.0 * math.log(800.0 / qr_neg) < 0.0
    assert drought_code(15.0, 22.0, 80.0, 8) == pytest.approx(6.964, rel=TOL, abs=TOL)

    # 4. Temperature below -2.8 counts as -2.8 (tested in month 7 where Lf=6.4 > 0 so V stays > 0)
    # At T = -2.8 or -15.0 in month 7: V = 0.36 * 0 + 6.4 = 6.4 -> D = 50 + 3.2 = 53.2
    assert drought_code(50.0, -2.8, 0.0, 7) == pytest.approx(53.2, rel=TOL, abs=TOL)
    assert drought_code(50.0, -15.0, 0.0, 7) == pytest.approx(53.2, rel=TOL, abs=TOL)
    assert drought_code(50.0, -2.0, 0.0, 7) > 53.2

    # 5. Negative V raised to 0: T=0, month=1 (Lf=-1.6) -> 0.36 * 2.8 - 1.6 = -0.592 -> V = 0
    assert drought_code(80.0, 0.0, 0.0, 1) == pytest.approx(80.0, rel=TOL, abs=TOL)

    # 6. Every month uses its exact Table 2 day-length factor (at T=20 so V > 0 for all months)
    table_2 = (-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6)
    assert DC_DAY_LENGTH_FACTOR == table_2
    for month, lf in enumerate(table_2, start=1):
        want_m = 40.0 + 0.5 * (0.36 * 22.8 + lf)
        assert drought_code(40.0, 20.0, 0.0, month) == pytest.approx(want_m, rel=TOL, abs=TOL)


def test_isi_bui_fwi_and_dsr_worked_by_hand_across_all_branches() -> None:
    """R10: ISI, BUI, FWI, and DSR match hand arithmetic across every branch and boundary."""
    # ISI: eqs 1, 24, 25, 26
    # At ffmc=85, wind=20:
    m_85 = 147.2 * 16.0 / 144.5
    want_isi = (
        0.208
        * math.exp(0.05039 * 20.0)
        * 91.9
        * math.exp(-0.1386 * m_85)
        * (1.0 + (m_85**5.31) / 4.93e7)
    )
    assert initial_spread_index(85.0, 20.0) == pytest.approx(want_isi, rel=TOL, abs=TOL)
    # At ffmc=101, wind=0 -> m=0, f(W)=1, f(F)=91.9 -> 0.208 * 91.9 = 19.1152
    assert initial_spread_index(101.0, 0.0) == pytest.approx(19.1152, rel=TOL, abs=TOL)

    # BUI: both codes 0 -> 0.0 (plain float)
    bui_zero = buildup_index(0, 0)
    assert type(bui_zero) is float and bui_zero == 0.0
    # dmc=0, dc>0 -> eq 27a gives 0.0
    assert buildup_index(0.0, 100.0) == 0.0
    # Branch 27a: P <= 0.4 * D (P=15, D=50 -> 15 <= 20): 0.8 * 15 * 50 / (15 + 20) = 600 / 35
    assert buildup_index(15.0, 50.0) == pytest.approx(600.0 / 35.0, rel=TOL, abs=TOL)
    # Exact boundary P == 0.4 * D (P=20, D=50): 0.8 * 20 * 50 / 40 = 20.0
    assert buildup_index(20.0, 50.0) == pytest.approx(20.0, rel=TOL, abs=TOL)
    # Branch 27b: P > 0.4 * D (P=50, D=20 -> 50 > 8), positive result
    want_bui_27b = 50.0 - (1.0 - 0.8 * 20.0 / (50.0 + 8.0)) * (0.92 + (0.0114 * 50.0) ** 1.7)
    assert buildup_index(50.0, 20.0) == pytest.approx(want_bui_27b, rel=TOL, abs=TOL)
    # Branch 27b: negative raw result raised to 0 (P=0.5, D=0 -> 0.5 - (0.92 + ...) < 0 -> 0.0)
    bui_floor = buildup_index(0.5, 0.0)
    assert type(bui_floor) is float and bui_floor == 0.0

    # FWI: both ranges of f(D) (boundary at 80) and B <= 1 vs B > 1
    # B <= 1 with BUI <= 80: isi=1.0, bui=10.0 -> f(D)=0.626*10^0.809 + 2, B = 0.1 * f(D) < 1
    fd_10 = 0.626 * (10.0**0.809) + 2.0
    b_le1 = 0.1 * 1.0 * fd_10
    assert b_le1 < 1.0
    assert fire_weather_index(1.0, 10.0) == pytest.approx(b_le1, rel=TOL, abs=TOL)
    # Exact B == 1.0: bui=0 -> f(D)=2.0, isi=5.0 -> B=1.0 -> FWI=1.0
    assert fire_weather_index(5.0, 0.0) == pytest.approx(1.0, rel=TOL, abs=TOL)
    # B > 1 with BUI == 80 (uses eq 28a, not 28b):
    fd_80 = 0.626 * (80.0**0.809) + 2.0
    b_80 = 0.1 * 8.0 * fd_80
    want_fwi_80 = math.exp(2.72 * ((0.434 * math.log(b_80)) ** 0.647))
    assert fire_weather_index(8.0, 80.0) == pytest.approx(want_fwi_80, rel=TOL, abs=TOL)
    # B > 1 with BUI == 80.1 (uses eq 28b):
    fd_80p1 = 1000.0 / (25.0 + 108.64 * math.exp(-0.023 * 80.1))
    b_80p1 = 0.1 * 8.0 * fd_80p1
    want_fwi_80p1 = math.exp(2.72 * ((0.434 * math.log(b_80p1)) ** 0.647))
    assert fire_weather_index(8.0, 80.1) == pytest.approx(want_fwi_80p1, rel=TOL, abs=TOL)

    # DSR: 0.0272 * FWI^1.77
    dsr_0 = daily_severity_rating(0)
    assert type(dsr_0) is float and dsr_0 == 0.0
    assert daily_severity_rating(1.0) == pytest.approx(0.0272, rel=TOL, abs=TOL)
    assert daily_severity_rating(20.0) == pytest.approx(0.0272 * (20.0**1.77), rel=TOL, abs=TOL)


_FUNCTION_SPECS: tuple[tuple[Any, tuple[tuple[str, float, float, bool], ...], bool], ...] = (
    (saturation_vapour_pressure_hpa, (("temp_c", -40.0, 50.0, False),), False),
    (
        relative_humidity_pct,
        (("temp_c", -40.0, 50.0, False), ("dewpoint_c", -40.0, 50.0, False)),
        False,
    ),
    (
        vapour_pressure_deficit_hpa,
        (("temp_c", -40.0, 50.0, False), ("rh_pct", 0.0, 100.0, False)),
        False,
    ),
    (emc_simard_pct, (("temp_f", -40.0, 140.0, False), ("rh_pct", 0.0, 100.0, False)), False),
    (emc_drying_pct, (("temp_c", -50.0, 60.0, False), ("rh_pct", 0.0, 100.0, False)), False),
    (emc_wetting_pct, (("temp_c", -50.0, 60.0, False), ("rh_pct", 0.0, 100.0, False)), False),
    (
        moisture_after_pct,
        (
            ("start_pct", 0.0, 1000.0, False),
            ("equilibrium_pct", 0.0, 1000.0, False),
            ("hours", 0.0, 100000.0, False),
            ("timelag_hours", 0.0, 100000.0, True),
        ),
        False,
    ),
    (
        fine_fuel_moisture_code,
        (
            ("previous", 0.0, 101.0, False),
            ("temp_c", -50.0, 60.0, False),
            ("rh_pct", 0.0, 100.0, False),
            ("wind_kmh", 0.0, 300.0, False),
            ("rain_mm", 0.0, 2000.0, False),
        ),
        False,
    ),
    (
        duff_moisture_code,
        (
            ("previous", 0.0, 10000.0, False),
            ("temp_c", -50.0, 60.0, False),
            ("rh_pct", 0.0, 100.0, False),
            ("rain_mm", 0.0, 2000.0, False),
        ),
        True,
    ),
    (
        drought_code,
        (
            ("previous", 0.0, 10000.0, False),
            ("temp_c", -50.0, 60.0, False),
            ("rain_mm", 0.0, 2000.0, False),
        ),
        True,
    ),
    (initial_spread_index, (("ffmc", 0.0, 101.0, False), ("wind_kmh", 0.0, 300.0, False)), False),
    (buildup_index, (("dmc", 0.0, 10000.0, False), ("dc", 0.0, 10000.0, False)), False),
    (fire_weather_index, (("isi", 0.0, 10000.0, False), ("bui", 0.0, 10000.0, False)), False),
    (daily_severity_rating, (("fwi", 0.0, 10000.0, False),), False),
)


def _mid_args(
    params: tuple[tuple[str, float, float, bool], ...], has_month: bool
) -> dict[str, Any]:
    args: dict[str, Any] = {name: (low + high) / 2.0 for name, low, high, _ in params}
    if "dewpoint_c" in args:
        args["dewpoint_c"] = args["temp_c"] - 5.0
    if has_month:
        args["month"] = 7
    return args


def test_every_physics_function_range_ends_and_just_outside_refusals() -> None:
    """R10: every physics function accepts range ends and refuses values just outside."""
    for fn, params, has_month in _FUNCTION_SPECS:
        for name, low, high, open_low in params:
            # High end accepted, one ulp above refused
            hi_args = _mid_args(params, has_month)
            hi_args[name] = high
            if name == "dewpoint_c":
                hi_args["temp_c"] = high
            res_hi = fn(**hi_args)
            assert type(res_hi) is float and math.isfinite(res_hi)

            over_args = dict(hi_args)
            over_args[name] = math.nextafter(high, math.inf)
            with pytest.raises(ValueError):
                fn(**over_args)

            # Low end accepted (or refused if open_low, with nextafter accepted)
            lo_args = _mid_args(params, has_month)
            if name == "temp_c" and "dewpoint_c" in lo_args:
                lo_args["dewpoint_c"] = low
            if open_low:
                lo_args[name] = low
                with pytest.raises(ValueError):
                    fn(**lo_args)
                just_above = dict(lo_args)
                just_above[name] = math.nextafter(low, math.inf)
                res_open = fn(**just_above)
                assert type(res_open) is float and math.isfinite(res_open)
            else:
                lo_args[name] = low
                res_lo = fn(**lo_args)
                assert type(res_lo) is float and math.isfinite(res_lo)

            under_args = dict(lo_args)
            under_args[name] = math.nextafter(low, -math.inf)
            with pytest.raises(ValueError):
                fn(**under_args)


def test_every_physics_function_refuses_bad_values_and_bad_months() -> None:
    """R10: every physics function refuses NaN, infinities, booleans, text, None, and bad months."""
    bad_values: tuple[object, ...] = (math.nan, math.inf, -math.inf, True, False, "10", None, [1.0])
    for fn, params, has_month in _FUNCTION_SPECS:
        for name, _, _, _ in params:
            for bad in bad_values:
                args = _mid_args(params, has_month)
                args[name] = bad
                with pytest.raises(ValueError):
                    fn(**args)
        if has_month:
            for bad_month in (0, 13, 7.0, -1, True, False, "7", None, math.nan, math.inf):
                args = _mid_args(params, has_month)
                args["month"] = bad_month
                with pytest.raises(ValueError):
                    fn(**args)
            # Both ends of month range (1 and 12) are accepted
            for valid_month in (1, 12):
                args = _mid_args(params, has_month)
                args["month"] = valid_month
                res = fn(**args)
                assert type(res) is float and math.isfinite(res)


def test_humidity_dewpoint_refusal_names_dewpoint_and_docstrings_cite_table_ii() -> None:
    """R10: refused dewpoint_c messages name dewpoint_c and humidity docstrings cite Table II."""
    for bad_td in (-40.1, 50.1, math.nan, math.inf, "10", True, None):
        with pytest.raises(ValueError) as exc_info:
            relative_humidity_pct(20.0, bad_td)  # type: ignore[arg-type]
        msg = str(exc_info.value)
        assert "dewpoint_c" in msg
        assert "temp_c" not in msg

    with pytest.raises(ValueError, match="dewpoint_c"):
        relative_humidity_pct(15.0, 16.0)

    for fn in (
        saturation_vapour_pressure_hpa,
        relative_humidity_pct,
        vapour_pressure_deficit_hpa,
    ):
        doc = fn.__doc__ or ""
        assert "Alduchov" in doc and "Table II" in doc
        assert "eq " not in doc.lower() and "equation" not in doc.lower()


def test_relative_humidity_exact_100_at_saturation_and_vpd_accepts() -> None:
    """R10: relative_humidity_pct returns exact 100.0 at saturation and VPD accepts it."""
    for temp in (-40.0, -40, -15.3, 0.0, 0, 18.7, 25.0, 50.0, 50):
        rh = relative_humidity_pct(temp, temp)
        assert type(rh) is float
        assert rh == 100.0
        vpd = vapour_pressure_deficit_hpa(temp, rh)
        assert type(vpd) is float
        assert vpd == 0.0

    for temp in (-40.0, -25.0, 0.0, 20.0, 50.0):
        td_below = math.nextafter(temp, -math.inf)
        if td_below >= -40.0:
            rh_sub = relative_humidity_pct(temp, td_below)
            assert rh_sub <= 100.0
            assert vapour_pressure_deficit_hpa(temp, rh_sub) >= 0.0
