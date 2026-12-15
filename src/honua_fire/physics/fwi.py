"""Canadian Forest Fire Weather Index System formulas (rule R10)."""

from __future__ import annotations

import math

from honua_fire.physics._args import _check_month, _check_range
from honua_fire.physics.moisture import emc_drying_pct, emc_wetting_pct

__all__ = [
    "DMC_DAY_LENGTH",
    "DC_DAY_LENGTH_FACTOR",
    "fine_fuel_moisture_code",
    "duff_moisture_code",
    "drought_code",
    "initial_spread_index",
    "buildup_index",
    "fire_weather_index",
    "daily_severity_rating",
]

DMC_DAY_LENGTH = (6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0)
DC_DAY_LENGTH_FACTOR = (-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6)


def _ffmc_to_moisture(ffmc: float) -> float:
    return 147.2 * (101.0 - ffmc) / (59.5 + ffmc)


def _ffmc_log_rate(ratio: float, temp_c: float, wind_kmh: float) -> float:
    k0 = 0.424 * (1.0 - ratio**1.7) + 0.0694 * math.sqrt(wind_kmh) * (1.0 - ratio**8)
    return float(k0 * 0.581 * math.exp(0.0365 * temp_c))


def fine_fuel_moisture_code(
    previous: float, temp_c: float, rh_pct: float, wind_kmh: float, rain_mm: float
) -> float:
    """Daily Fine Fuel Moisture Code step (Van Wagner and Pickett 1985, equations 1 to 10)."""
    fo = _check_range("previous", previous, 0.0, 101.0)
    ed = emc_drying_pct(temp_c, rh_pct)
    t = float(temp_c)
    h = float(rh_pct)
    w = _check_range("wind_kmh", wind_kmh, 0.0, 300.0)
    ro = _check_range("rain_mm", rain_mm, 0.0, 2000.0)
    mo = _ffmc_to_moisture(fo)
    if ro > 0.5:
        rf = ro - 0.5
        mr = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        if mo > 150.0:
            mr += 0.0015 * ((mo - 150.0) ** 2) * math.sqrt(rf)
        mo = min(mr, 250.0)
    if mo > ed:
        kd = _ffmc_log_rate(h / 100.0, t, w)
        m = ed + (mo - ed) * (10.0 ** (-kd))
    else:
        ew = emc_wetting_pct(t, h)
        if mo < ew:
            kw = _ffmc_log_rate((100.0 - h) / 100.0, t, w)
            m = ew - (ew - mo) * (10.0 ** (-kw))
        else:
            m = mo
    ffmc = 59.5 * (250.0 - m) / (147.2 + m)
    return float(min(101.0, max(0.0, ffmc)))


def duff_moisture_code(
    previous: float, temp_c: float, rh_pct: float, rain_mm: float, month: int
) -> float:
    """Daily Duff Moisture Code step (Van Wagner and Pickett 1985, equations 11 to 17, Table 1)."""
    po = _check_range("previous", previous, 0.0, 10000.0)
    t = _check_range("temp_c", temp_c, -50.0, 60.0)
    h = _check_range("rh_pct", rh_pct, 0.0, 100.0)
    ro = _check_range("rain_mm", rain_mm, 0.0, 2000.0)
    m_idx = _check_month(month) - 1
    if ro > 1.5:
        re = 0.92 * ro - 1.27
        mo = 20.0 + 280.0 / math.exp(0.023 * po)
        if po <= 33.0:
            b = 100.0 / (0.5 + 0.3 * po)
        elif po <= 65.0:
            b = 14.0 - 1.3 * math.log(po)
        else:
            b = 6.2 * math.log(po) - 17.2
        mr = mo + 1000.0 * re / (48.77 + b * re)
        po = max(0.0, 43.43 * (5.6348 - math.log(mr - 20.0)))
    t_eff = max(t, -1.1)
    k = 1.894 * (t_eff + 1.1) * (100.0 - h) * DMC_DAY_LENGTH[m_idx] * 1e-6
    return po + 100.0 * k


def drought_code(previous: float, temp_c: float, rain_mm: float, month: int) -> float:
    """Daily Drought Code step (Van Wagner and Pickett 1985, equations 18 to 23, Table 2)."""
    do = _check_range("previous", previous, 0.0, 10000.0)
    t = _check_range("temp_c", temp_c, -50.0, 60.0)
    ro = _check_range("rain_mm", rain_mm, 0.0, 2000.0)
    m_idx = _check_month(month) - 1
    if ro > 2.8:
        rd = 0.83 * ro - 1.27
        qo = 800.0 * math.exp(-do / 400.0)
        qr = qo + 3.937 * rd
        do = max(0.0, 400.0 * math.log(800.0 / qr))
    t_eff = max(t, -2.8)
    v = max(0.0, 0.36 * (t_eff + 2.8) + DC_DAY_LENGTH_FACTOR[m_idx])
    return do + 0.5 * v


def initial_spread_index(ffmc: float, wind_kmh: float) -> float:
    """Initial Spread Index from FFMC and wind (Van Wagner and Pickett 1985, eqs 1, 24 to 26)."""
    f = _check_range("ffmc", ffmc, 0.0, 101.0)
    w = _check_range("wind_kmh", wind_kmh, 0.0, 300.0)
    m = _ffmc_to_moisture(f)
    f_w = math.exp(0.05039 * w)
    f_f = 91.9 * math.exp(-0.1386 * m) * (1.0 + (m**5.31) / 4.93e7)
    return float(0.208 * f_w * f_f)


def buildup_index(dmc: float, dc: float) -> float:
    """Buildup Index from DMC and DC (Van Wagner and Pickett 1985, equations 27a and 27b)."""
    p = _check_range("dmc", dmc, 0.0, 10000.0)
    d = _check_range("dc", dc, 0.0, 10000.0)
    if p == 0.0 and d == 0.0:
        return 0.0
    if p <= 0.4 * d:
        return 0.8 * p * d / (p + 0.4 * d)
    return float(max(0.0, p - (1.0 - 0.8 * d / (p + 0.4 * d)) * (0.92 + (0.0114 * p) ** 1.7)))


def fire_weather_index(isi: float, bui: float) -> float:
    """Fire Weather Index from ISI and BUI (Van Wagner and Pickett 1985, equations 28a to 30b)."""
    r = _check_range("isi", isi, 0.0, 10000.0)
    u = _check_range("bui", bui, 0.0, 10000.0)
    if u <= 80.0:
        f_d = 0.626 * (u**0.809) + 2.0
    else:
        f_d = 1000.0 / (25.0 + 108.64 * math.exp(-0.023 * u))
    b = float(0.1 * r * f_d)
    if b > 1.0:
        return math.exp(2.72 * ((0.434 * math.log(b)) ** 0.647))
    return b


def daily_severity_rating(fwi: float) -> float:
    """Daily Severity Rating from FWI (Van Wagner and Pickett 1985, equation 31)."""
    s = _check_range("fwi", fwi, 0.0, 10000.0)
    return float(0.0272 * (s**1.77))
