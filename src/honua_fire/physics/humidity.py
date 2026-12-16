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
    """Saturation vapour pressure in hPa (Alduchov and Eskridge 1996, DOE/ER/61011-T6, Table II)."""
    t = _check_range("temp_c", temp_c, -40.0, 50.0)
    return 6.1094 * math.exp(17.625 * t / (243.04 + t))


def relative_humidity_pct(temp_c: float, dewpoint_c: float) -> float:
    """Relative humidity in percent (Alduchov and Eskridge 1996, DOE/ER/61011-T6, Table II)."""
    t = _check_range("temp_c", temp_c, -40.0, 50.0)
    td = _check_range("dewpoint_c", dewpoint_c, -40.0, 50.0)
    if td > t:
        raise ValueError("dewpoint_c must not exceed temp_c")
    return 100.0 * (saturation_vapour_pressure_hpa(td) / saturation_vapour_pressure_hpa(t))


def vapour_pressure_deficit_hpa(temp_c: float, rh_pct: float) -> float:
    """Vapour pressure deficit in hPa (Alduchov and Eskridge 1996, DOE/ER/61011-T6, Table II)."""
    es = saturation_vapour_pressure_hpa(temp_c)
    rh = _check_range("rh_pct", rh_pct, 0.0, 100.0)
    return es * (1.0 - rh / 100.0)
