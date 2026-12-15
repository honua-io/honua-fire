"""Equilibrium moisture content and time-lag fuel moisture formulas (rule R10)."""

from __future__ import annotations

import math

from honua_fire.physics._args import _check_range

__all__ = [
    "emc_simard_pct",
    "emc_drying_pct",
    "emc_wetting_pct",
    "moisture_after_pct",
]


def emc_simard_pct(temp_f: float, rh_pct: float) -> float:
    """Equilibrium moisture content in percent (Cohen and Deeming 1985, equations 1a to 1c)."""
    t = _check_range("temp_f", temp_f, -40.0, 140.0)
    h = _check_range("rh_pct", rh_pct, 0.0, 100.0)
    if h < 10.0:
        return 0.03229 + 0.281073 * h - 0.000578 * t * h
    if h < 50.0:
        return 2.22749 + 0.160107 * h - 0.014784 * t
    return 21.0606 + 0.005565 * h * h - 0.00035 * h * t - 0.483199 * h


def _fwi_emc(temp_c: float, rh_pct: float, coef: float, power: float, exp_coef: float) -> float:
    t = _check_range("temp_c", temp_c, -50.0, 60.0)
    h = _check_range("rh_pct", rh_pct, 0.0, 100.0)
    return float(
        coef * (h**power)
        + exp_coef * math.exp((h - 100.0) / 10.0)
        + 0.18 * (21.1 - t) * (1.0 - math.exp(-0.115 * h))
    )


def emc_drying_pct(temp_c: float, rh_pct: float) -> float:
    """Fine fuel drying equilibrium moisture content (Van Wagner and Pickett 1985, equation 4)."""
    return _fwi_emc(temp_c, rh_pct, 0.942, 0.679, 11.0)


def emc_wetting_pct(temp_c: float, rh_pct: float) -> float:
    """Fine fuel wetting equilibrium moisture content (Van Wagner and Pickett 1985, equation 5)."""
    return _fwi_emc(temp_c, rh_pct, 0.618, 0.753, 10.0)


def moisture_after_pct(
    start_pct: float, equilibrium_pct: float, hours: float, timelag_hours: float
) -> float:
    """Fuel moisture content after a time-lag step (Mandel and others 2014, equation 2)."""
    m0 = _check_range("start_pct", start_pct, 0.0, 1000.0)
    eq = _check_range("equilibrium_pct", equilibrium_pct, 0.0, 1000.0)
    dt = _check_range("hours", hours, 0.0, 100000.0)
    tau = _check_range("timelag_hours", timelag_hours, 0.0, 100000.0, open_low=True)
    return eq + (m0 - eq) * math.exp(-dt / tau)
