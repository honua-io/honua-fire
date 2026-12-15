"""Atmospheric humidity reference formulas (rule R10)."""

from __future__ import annotations

import math

from honua_fire.physics._args import _check_range

__all__ = [
    "saturation_vapour_pressure_hpa",
    "relative_humidity_pct",
    "vapour_pressure_deficit_hpa",
]


def saturation_vapour_pressure_hpa(temp_c: float) -> float:
    """Saturation vapour pressure in hPa over water (Alduchov and Eskridge 1996, AEKR eq 21)."""
    t = _check_range("temp_c", temp_c, -40.0, 50.0)
    return 6.1094 * math.exp(17.625 * t / (243.04 + t))


def relative_humidity_pct(temp_c: float, dewpoint_c: float) -> float:
    """Relative humidity from temperature and dewpoint (Alduchov and Eskridge 1996, AEKR eq 21)."""
    es_t = saturation_vapour_pressure_hpa(temp_c)
    es_td = saturation_vapour_pressure_hpa(dewpoint_c)
    if dewpoint_c > temp_c:
        raise ValueError("dewpoint_c must not exceed temp_c")
    return 100.0 * es_td / es_t


def vapour_pressure_deficit_hpa(temp_c: float, rh_pct: float) -> float:
    """Vapour pressure deficit in hPa (Alduchov and Eskridge 1996, AEKR eq 21)."""
    es = saturation_vapour_pressure_hpa(temp_c)
    rh = _check_range("rh_pct", rh_pct, 0.0, 100.0)
    return es * (1.0 - rh / 100.0)
