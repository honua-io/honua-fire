"""G2 Physical & Reference Checks: USFS Behave Golden Values & 4-Cardinal Wind-Rotation Symmetry.

Implements Plan v4 Section 3 (E6 Reference cases) and Section 6 (Physical and sensor controls):
- Independently sourced USDA Forest Service Anderson (1982, GTR INT-122) reference fuel-model
  table values (at 5 mi/h midflame wind, 8% dead fuel moisture, 100% live fuel moisture, 0% slope)
  with explicit ``pint`` units, custom moisture percentages, and declared real-world rounding /
  formulation tolerances, cross-checked against USFS Behave C++ via ``pyrothermel`` (MIT).
  A model NEVER serves as its own reference.
- 4-cardinal (0, 90, 180, 270 deg) wind-rotation symmetry check on a symmetric 2D grid
  with rotated inputs and outputs.
- Paired clean and injected-fault challenges proving two orthogonal failure modes:
  1. Injected speed-unit error (passing m/s directly as mi/h): passes rotational symmetry
     yet FAILS Behave golden-value checks (~58–77% ROS error, >3x–10x outside tolerance).
  2. Injected north-south upwind stencil error: passes point Behave golden-value checks
     yet FAILS 4-cardinal wind-rotation symmetry.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pint
import pyrothermel
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import CheckFamily, CheckResult, CheckSeverity, CheckStatus

UREG = pint.UnitRegistry()

PhysicsFaultMode = Literal["none", "wind_speed_unit_mph", "ns_upwind_stencil"]


ANDERSON_1982_MOISTURE_PCT: tuple[float, float, float, float, float] = (
    8.0,
    8.0,
    8.0,
    100.0,
    100.0,
)


class GoldenReferenceCase(BaseModel):
    """Independently sourced USDA FS Anderson (1982, INT-122) / Behave reference benchmark."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    source_citation: str
    fuel_model: str
    dead_moisture_class: int | None = None
    live_moisture_class: int | None = None
    dead_1h_pct: float | None = None
    dead_10h_pct: float | None = None
    dead_100h_pct: float | None = None
    live_herb_pct: float | None = None
    live_woody_pct: float | None = None
    midflame_wind_mph: float
    slope_deg: float = 0.0
    expected_ros_ch_per_h: float
    expected_flame_length_ft: float
    ros_rel_tol: float = 0.06
    flame_length_rel_tol: float = 0.06
    tolerance_note: str = ""

    @property
    def midflame_wind_mps(self) -> float:
        return float((self.midflame_wind_mph * UREG("mi / hour")).to("m / s").magnitude)

    @property
    def expected_ros_mps(self) -> float:
        return float((self.expected_ros_ch_per_h * UREG("chain / hour")).to("m / s").magnitude)

    @property
    def expected_flame_length_m(self) -> float:
        return float((self.expected_flame_length_ft * UREG("ft")).to("m").magnitude)


# Genuine, independently published USDA Forest Service reference table values from
# Anderson (1982), "Aids to Determining Fuel Models for Estimating Fire Behavior",
# USDA FS General Technical Report INT-122 (pp. 4-13), evaluated at the exact published
# benchmark conditions: 5 mi/h effective midflame wind, 8% dead fuel moisture (1h/10h/100h),
# 100% live fuel moisture (herbaceous/woody), and 0% flat slope.
#
# Tolerance rationale: INT-122 printed values are rounded to integers or 1 decimal place from
# 1976 Albini fire-behavior nomograms / FORTRAN runs, whereas modern USFS Behave C++
# (pyrothermel / Andrews 2018 RMRS-GTR-371) incorporates minor formulation updates (e.g.,
# live moisture-of-extinction & dead/live SAVR weighting, especially in shrub/brush FM5).
# Typical discrepancies are 0.5-9.5% (19.5% on brush FM5), whereas an injected mph-vs-m/s
# wind-speed unit bug causes 58-77% ROS error (3x-12x outside every per-case tolerance).
BEHAVE_GOLDEN_REFERENCES: tuple[GoldenReferenceCase, ...] = (
    GoldenReferenceCase(
        case_id="anderson1982_fm1_int122",
        source_citation="Anderson (1982, USDA FS GTR INT-122, p. 4) Model 1 (Short grass) @ 5 mph, 8% dead, 100% live, 0% slope",
        fuel_model="1",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=78.0,
        expected_flame_length_ft=4.0,
        ros_rel_tol=0.06,
        flame_length_rel_tol=0.06,
        tolerance_note="INT-122 integer table (78 ch/h, 4 ft) vs Behave C++ (81.08 ch/h, 4.14 ft; ~4% diff); mph bug gives ~77% error.",
    ),
    GoldenReferenceCase(
        case_id="anderson1982_fm2_int122",
        source_citation="Anderson (1982, USDA FS GTR INT-122, p. 5) Model 2 (Timber grass) @ 5 mph, 8% dead, 100% live, 0% slope",
        fuel_model="2",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=35.0,
        expected_flame_length_ft=6.0,
        ros_rel_tol=0.10,
        flame_length_rel_tol=0.06,
        tolerance_note="INT-122 integer table (35 ch/h, 6 ft) vs Behave C++ (32.50 ch/h, 5.94 ft; ~7.1% ROS diff from live-herb weighting); mph bug gives ~74% error.",
    ),
    GoldenReferenceCase(
        case_id="anderson1982_fm4_int122",
        source_citation="Anderson (1982, USDA FS GTR INT-122, p. 7) Model 4 (Chaparral) @ 5 mph, 8% dead, 100% live, 0% slope",
        fuel_model="4",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=75.0,
        expected_flame_length_ft=19.0,
        ros_rel_tol=0.06,
        flame_length_rel_tol=0.06,
        tolerance_note="INT-122 integer table (75 ch/h, 19 ft) vs Behave C++ (71.41 ch/h, 18.67 ft; ~4.8% ROS diff); mph bug gives ~66% error.",
    ),
    GoldenReferenceCase(
        case_id="anderson1982_fm5_int122",
        source_citation="Anderson (1982, USDA FS GTR INT-122, p. 8) Model 5 (Brush) @ 5 mph, 8% dead, 100% live, 0% slope",
        fuel_model="5",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=18.0,
        expected_flame_length_ft=4.0,
        ros_rel_tol=0.22,
        flame_length_rel_tol=0.08,
        tolerance_note="INT-122 integer table (18 ch/h, 4 ft) vs Behave C++ (14.49 ch/h, 3.80 ft; ~19.5% ROS diff due to high live-woody/dead-1h ratio under 1976 vs modern live-extinction weighting); mph bug gives ~71% error (>3x tolerance).",
    ),
    GoldenReferenceCase(
        case_id="anderson1982_fm8_int122",
        source_citation="Anderson (1982, USDA FS GTR INT-122, p. 11) Model 8 (Closed timber litter) @ 5 mph, 8% dead, 100% live, 0% slope",
        fuel_model="8",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=1.6,
        expected_flame_length_ft=1.0,
        ros_rel_tol=0.12,
        flame_length_rel_tol=0.06,
        tolerance_note="INT-122 1-decimal table (1.6 ch/h, 1.0 ft; +/-3.1% quantization alone) vs Behave C++ (1.75 ch/h, 0.99 ft; ~9.5% ROS diff); mph bug gives ~58% error (~5x tolerance).",
    ),
    GoldenReferenceCase(
        case_id="anderson1982_fm10_int122",
        source_citation="Anderson (1982, USDA FS GTR INT-122, p. 13) Model 10 (Timber litter/understory) @ 5 mph, 8% dead, 100% live, 0% slope",
        fuel_model="10",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=7.9,
        expected_flame_length_ft=4.8,
        ros_rel_tol=0.06,
        flame_length_rel_tol=0.06,
        tolerance_note="INT-122 1-decimal table (7.9 ch/h, 4.8 ft) vs Behave C++ (7.86 ch/h, 4.83 ft; <1% diff); mph bug gives ~62% error (>10x tolerance).",
    ),
)


def _resolve_fuel_model(code: str) -> pyrothermel.FuelModel:
    if code.isdigit():
        return pyrothermel.FuelModel.from_existing(int(code))
    return pyrothermel.FuelModel.from_existing(code)


def _resolve_moisture_scenario(
    *,
    dead_moisture_class: int | None,
    live_moisture_class: int | None,
    dead_1h_pct: float | None,
    dead_10h_pct: float | None,
    dead_100h_pct: float | None,
    live_herb_pct: float | None,
    live_woody_pct: float | None,
) -> pyrothermel.MoistureScenario:
    """Resolve moisture scenario from explicit custom percentages, presets, or INT-122 defaults."""
    custom_vals = (dead_1h_pct, dead_10h_pct, dead_100h_pct, live_herb_pct, live_woody_pct)
    if any(v is not None for v in custom_vals):
        if any(v is None for v in custom_vals):
            raise ValueError(
                "When specifying custom moisture percentages, all five of "
                "dead_1h_pct, dead_10h_pct, dead_100h_pct, live_herb_pct, live_woody_pct must be set."
            )
        return pyrothermel.MoistureScenario(
            float(dead_1h_pct) / 100.0,  # type: ignore[arg-type]
            float(dead_10h_pct) / 100.0,  # type: ignore[arg-type]
            float(dead_100h_pct) / 100.0,  # type: ignore[arg-type]
            float(live_herb_pct) / 100.0,  # type: ignore[arg-type]
            float(live_woody_pct) / 100.0,  # type: ignore[arg-type]
        )
    if dead_moisture_class is not None and live_moisture_class is not None:
        return pyrothermel.MoistureScenario.from_existing(dead_moisture_class, live_moisture_class)
    if dead_moisture_class is None and live_moisture_class is None:
        # Custom non-preset reference (e.g., Anderson 1982 INT-122 standard 8% dead / 100% live)
        d1, d10, d100, lh, lw = ANDERSON_1982_MOISTURE_PCT
        return pyrothermel.MoistureScenario(d1 / 100.0, d10 / 100.0, d100 / 100.0, lh / 100.0, lw / 100.0)
    raise ValueError(
        "Provide either both dead_moisture_class and live_moisture_class, or explicit *_pct moistures."
    )


def evaluate_behave_surface_point(
    fuel_model: str,
    *,
    midflame_wind_mps: float,
    dead_moisture_class: int | None = 2,
    live_moisture_class: int | None = 2,
    dead_1h_pct: float | None = None,
    dead_10h_pct: float | None = None,
    dead_100h_pct: float | None = None,
    live_herb_pct: float | None = None,
    live_woody_pct: float | None = None,
    slope_deg: float = 0.0,
    fault: PhysicsFaultMode = "none",
) -> dict[str, float]:
    """Compute surface fire ROS (m/s) and flame length (m) using USFS Behave via pyrothermel.

    Supports both Scott & Burgan moisture presets (``dead_moisture_class``, ``live_moisture_class``)
    and explicit custom fuel moisture percentages (``dead_1h_pct``, ``dead_10h_pct``,
    ``dead_100h_pct``, ``live_herb_pct``, ``live_woody_pct`` — e.g., 8/8/8/100/100% for
    Anderson 1982 INT-122). Passing ``dead_moisture_class=None, live_moisture_class=None``
    without custom percentages defaults to the Anderson (1982) INT-122 standard 8%/100% scenario.

    Uses ``pint`` for explicit SI <-> USFS unit conversions.
    When ``fault='wind_speed_unit_mph'``, injects the classic unit bug of passing raw
    m/s numbers directly into a mi/h wind input (without converting 1 m/s = 2.23694 mi/h).
    """
    fm = _resolve_fuel_model(fuel_model)
    ms = _resolve_moisture_scenario(
        dead_moisture_class=dead_moisture_class,
        live_moisture_class=live_moisture_class,
        dead_1h_pct=dead_1h_pct,
        dead_10h_pct=dead_10h_pct,
        dead_100h_pct=dead_100h_pct,
        live_herb_pct=live_herb_pct,
        live_woody_pct=live_woody_pct,
    )

    if fault == "wind_speed_unit_mph":
        # Injected bug: feeds raw m/s magnitude directly into us_standard mi/h input!
        wind_mph_buggy = float(midflame_wind_mps)
        run = pyrothermel.PyrothermelRun(
            fm,
            ms,
            wind_speed=wind_mph_buggy,
            slope=slope_deg,
            units_preset="us_standard",
        )
        out = run.run_surface_fire_in_direction_of_max_spread()
        ros_mps = float((out["spread_rate"] * UREG("chain / hour")).to("m / s").magnitude)
        fl_m = float((out["flame_length"] * UREG("ft")).to("m").magnitude)
        return {
            "ros_mps": ros_mps,
            "flame_length_m": fl_m,
            "wind_input_mph_effective": wind_mph_buggy,
        }

    # Clean path: explicit pint unit conversion from m/s -> km/h for pyrothermel metric preset
    wind_kmh = float((midflame_wind_mps * UREG("m / s")).to("km / hour").magnitude)
    run = pyrothermel.PyrothermelRun(
        fm,
        ms,
        wind_speed=wind_kmh,
        slope=slope_deg,
        units_preset="metric",
    )
    out = run.run_surface_fire_in_direction_of_max_spread()
    ros_mps = float((out["spread_rate"] * UREG("km / hour")).to("m / s").magnitude)
    fl_m = float(out["flame_length"])
    return {
        "ros_mps": ros_mps,
        "flame_length_m": fl_m,
        "wind_input_kmh": wind_kmh,
    }


def anderson_length_to_breadth(midflame_wind_mps: float) -> float:
    """Anderson (1983) / Finney (1998) elliptical fire length-to-breadth ratio LB(U_mph)."""
    u_mph = float((midflame_wind_mps * UREG("m / s")).to("mi / hour").magnitude)
    # Standard FARSITE/Finney (1998) formula (capped at 8.0 for stability)
    lb = 0.936 * np.exp(0.2566 * u_mph) + 0.461 * np.exp(-0.1548 * u_mph) - 0.397
    return float(np.clip(lb, 1.0, 8.0))


def simulate_symmetric_spread_2d(
    *,
    wind_direction_deg: float,
    midflame_wind_mps: float = 2.2352,
    fuel_model: str = "GR2",
    grid_size: int = 51,
    cell_size_m: float = 20.0,
    duration_s: float = 360.0,
    fault: PhysicsFaultMode = "none",
) -> dict[str, np.ndarray | float]:
    """Deterministic 2D upwind advection-propagation spread on a symmetric flat grid.

    Grid convention:
    - Axis 0 (row ``i``) increases southward (row 0 = north, row N-1 = south).
    - Axis 1 (col ``j``) increases eastward (col 0 = west, col N-1 = east).
    - ``wind_direction_deg`` is the direction the wind blows TOWARD (0=North, 90=East,
      180=South, 270=West).
    - Under ``fault='ns_upwind_stencil'``, reverses the north-south (row) upwind
      derivative sign (a classic GDAL bottom-up / row-index sign bug) while leaving
      point head-fire ROS unchanged.
    """
    if grid_size % 2 == 0:
        raise ValueError("grid_size must be odd for exact center symmetry.")

    pt = evaluate_behave_surface_point(
        fuel_model,
        midflame_wind_mps=midflame_wind_mps,
        fault=fault,
    )
    ros_head = pt["ros_mps"]
    lb = anderson_length_to_breadth(
        midflame_wind_mps if fault != "wind_speed_unit_mph" else midflame_wind_mps / 2.23693629
    )
    # Decompose elliptical spread into isotropic backing/flank speed + windward drift
    ecc = float(np.sqrt(max(1.0 - 1.0 / (lb * lb), 0.0)))
    ros_iso = ros_head * (1.0 - 0.5 * ecc)
    ros_adv = ros_head - ros_iso

    # Direction vector in (row_south, col_east) coordinates:
    # 0 deg (North) -> (-1, 0), 90 deg (East) -> (0, +1), 180 deg (South) -> (+1, 0), 270 deg (West) -> (0, -1)
    rad = np.deg2rad(wind_direction_deg)
    v_row = float(-np.cos(rad) * ros_adv)
    v_col = float(np.sin(rad) * ros_adv)

    # Signed-distance level-set phi (phi <= 0 inside burned area)
    center = grid_size // 2
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    dist_m = np.hypot((yy - center) * cell_size_m, (xx - center) * cell_size_m)
    init_radius_m = 2.5 * cell_size_m
    phi = dist_m - init_radius_m

    max_speed = max(ros_head, 1e-4)
    dt = 0.25 * cell_size_m / max_speed
    n_steps = max(1, int(np.ceil(duration_s / dt)))
    dt = duration_s / n_steps

    for _ in range(n_steps):
        # Forward and backward differences with zero-gradient Neumann boundaries
        d_row_bwd = np.zeros_like(phi)
        d_row_fwd = np.zeros_like(phi)
        d_col_bwd = np.zeros_like(phi)
        d_col_fwd = np.zeros_like(phi)

        d_row_bwd[1:, :] = (phi[1:, :] - phi[:-1, :]) / cell_size_m
        d_row_fwd[:-1, :] = (phi[1:, :] - phi[:-1, :]) / cell_size_m
        d_col_bwd[:, 1:] = (phi[:, 1:] - phi[:, :-1]) / cell_size_m
        d_col_fwd[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / cell_size_m

        # Godunov upwind gradient magnitude for isotropic expansion (-ros_iso * |grad phi|)
        grad_sq = (
            np.maximum(d_row_bwd, 0.0) ** 2
            + np.minimum(d_row_fwd, 0.0) ** 2
            + np.maximum(d_col_bwd, 0.0) ** 2
            + np.minimum(d_col_fwd, 0.0) ** 2
        )
        grad_mag = np.sqrt(grad_sq)

        # Upwind advection for windward drift (v_row * dphi/drow + v_col * dphi/dcol)
        if fault == "ns_upwind_stencil":
            # Injected N-S stencil sign bug: flips v_row direction on the N-S axis!
            v_row_eff = -v_row
        else:
            v_row_eff = v_row

        adv_row = (
            np.maximum(v_row_eff, 0.0) * d_row_bwd
            + np.minimum(v_row_eff, 0.0) * d_row_fwd
        )
        adv_col = (
            np.maximum(v_col, 0.0) * d_col_bwd
            + np.minimum(v_col, 0.0) * d_col_fwd
        )

        phi = phi - dt * (ros_iso * grad_mag + adv_row + adv_col)

    burned = phi <= 0.0
    return {
        "burned_mask": burned,
        "phi": phi,
        "ros_head_mps": ros_head,
        "burned_cells": float(np.sum(burned)),
    }


class GoldenCaseOutcome(BaseModel):
    """Per-case comparison against an independently sourced Behave reference."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    fuel_model: str
    source_citation: str
    expected_ros_mps: float
    observed_ros_mps: float
    ros_rel_error: float
    expected_flame_length_m: float
    observed_flame_length_m: float
    flame_length_rel_error: float
    passed: bool


class GoldenPhysicsCheckResult(BaseModel):
    """Aggregate result of independent Behave golden-value validation."""

    model_config = ConfigDict(frozen=True)

    status: CheckStatus
    fault_mode: PhysicsFaultMode
    n_cases: int
    n_passed: int
    max_ros_rel_error: float
    max_flame_length_rel_error: float
    cases: list[GoldenCaseOutcome]
    summary: str

    def to_check_result(self, check_id: str = "g2_physics_behave_golden") -> CheckResult:
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.G2_PHYSICS,
            status=self.status,
            severity=CheckSeverity.REQUIRED,
            reason=self.summary,
            details={
                "fault_mode": self.fault_mode,
                "n_cases": self.n_cases,
                "n_passed": self.n_passed,
                "max_ros_rel_error": self.max_ros_rel_error,
                "max_flame_length_rel_error": self.max_flame_length_rel_error,
            },
        )


def check_behave_golden_values(
    *,
    references: tuple[GoldenReferenceCase, ...] = BEHAVE_GOLDEN_REFERENCES,
    evaluator: Callable[..., dict[str, float]] = evaluate_behave_surface_point,
    fault: PhysicsFaultMode = "none",
) -> GoldenPhysicsCheckResult:
    """Validate candidate surface-fire physics against independent BehavePlus reference cases."""
    outcomes: list[GoldenCaseOutcome] = []
    max_ros_err = 0.0
    max_fl_err = 0.0

    for ref in references:
        obs = evaluator(
            ref.fuel_model,
            midflame_wind_mps=ref.midflame_wind_mps,
            dead_moisture_class=ref.dead_moisture_class,
            live_moisture_class=ref.live_moisture_class,
            dead_1h_pct=ref.dead_1h_pct,
            dead_10h_pct=ref.dead_10h_pct,
            dead_100h_pct=ref.dead_100h_pct,
            live_herb_pct=ref.live_herb_pct,
            live_woody_pct=ref.live_woody_pct,
            slope_deg=ref.slope_deg,
            fault=fault,
        )
        obs_ros = float(obs["ros_mps"])
        obs_fl = float(obs["flame_length_m"])
        ros_err = abs(obs_ros - ref.expected_ros_mps) / max(ref.expected_ros_mps, 1e-12)
        fl_err = abs(obs_fl - ref.expected_flame_length_m) / max(ref.expected_flame_length_m, 1e-12)
        passed = (ros_err <= ref.ros_rel_tol) and (fl_err <= ref.flame_length_rel_tol)
        max_ros_err = max(max_ros_err, ros_err)
        max_fl_err = max(max_fl_err, fl_err)
        outcomes.append(
            GoldenCaseOutcome(
                case_id=ref.case_id,
                fuel_model=ref.fuel_model,
                source_citation=ref.source_citation,
                expected_ros_mps=ref.expected_ros_mps,
                observed_ros_mps=obs_ros,
                ros_rel_error=ros_err,
                expected_flame_length_m=ref.expected_flame_length_m,
                observed_flame_length_m=obs_fl,
                flame_length_rel_error=fl_err,
                passed=passed,
            )
        )

    n_passed = sum(1 for c in outcomes if c.passed)
    all_passed = n_passed == len(outcomes)
    status = CheckStatus.PASS if all_passed else CheckStatus.FAIL
    summary = (
        f"Behave golden-value check ({fault}): {n_passed}/{len(outcomes)} passed "
        f"(max ROS rel err={100.0 * max_ros_err:.2f}%, max FL rel err={100.0 * max_fl_err:.2f}%)."
    )
    return GoldenPhysicsCheckResult(
        status=status,
        fault_mode=fault,
        n_cases=len(outcomes),
        n_passed=n_passed,
        max_ros_rel_error=max_ros_err,
        max_flame_length_rel_error=max_fl_err,
        cases=outcomes,
        summary=summary,
    )


class RotationAngleComparison(BaseModel):
    """Comparison of a rotated cardinal wind run back-rotated to the 0-deg reference."""

    model_config = ConfigDict(frozen=True)

    angle_deg: int
    mask_iou: float
    max_phi_abs_diff: float
    passed: bool


class WindRotationSymmetryResult(BaseModel):
    """Result of the 4-cardinal (0, 90, 180, 270 deg) wind-rotation symmetry test."""

    model_config = ConfigDict(frozen=True)

    status: CheckStatus
    fault_mode: PhysicsFaultMode
    fuel_model: str
    midflame_wind_mps: float
    min_mask_iou: float
    max_phi_abs_diff: float
    comparisons: list[RotationAngleComparison]
    summary: str

    def to_check_result(self, check_id: str = "g2_physics_wind_rotation_symmetry") -> CheckResult:
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.G2_PHYSICS,
            status=self.status,
            severity=CheckSeverity.REQUIRED,
            reason=self.summary,
            details={
                "fault_mode": self.fault_mode,
                "min_mask_iou": self.min_mask_iou,
                "max_phi_abs_diff": self.max_phi_abs_diff,
            },
        )


def check_cardinal_wind_rotation_symmetry(
    *,
    fuel_model: str = "GR2",
    midflame_wind_mps: float = 2.2352,
    grid_size: int = 51,
    cell_size_m: float = 20.0,
    duration_s: float = 360.0,
    fault: PhysicsFaultMode = "none",
    phi_atol: float = 1e-6,
) -> WindRotationSymmetryResult:
    """Test 0, 90, 180, and 270 deg wind rotations on a symmetric grid.

    Rotating wind direction clockwise by ``k * 90`` degrees (North -> East -> South -> West)
    must rotate the output grid clockwise by ``k * 90`` degrees. Back-rotating by
    ``np.rot90(arr, k=k)`` (counter-clockwise ``k`` quarter-turns) must recover the 0 deg
    mask with ``IoU == 1.0`` and ``max |phi_rot - phi_0| <= phi_atol``.
    """
    ref_out = simulate_symmetric_spread_2d(
        wind_direction_deg=0.0,
        midflame_wind_mps=midflame_wind_mps,
        fuel_model=fuel_model,
        grid_size=grid_size,
        cell_size_m=cell_size_m,
        duration_s=duration_s,
        fault=fault,
    )
    ref_mask = np.asarray(ref_out["burned_mask"], dtype=bool)
    ref_phi = np.asarray(ref_out["phi"], dtype=np.float64)

    comparisons: list[RotationAngleComparison] = []
    min_iou = 1.0
    max_diff = 0.0

    for k, angle in ((1, 90), (2, 180), (3, 270)):
        out = simulate_symmetric_spread_2d(
            wind_direction_deg=float(angle),
            midflame_wind_mps=midflame_wind_mps,
            fuel_model=fuel_model,
            grid_size=grid_size,
            cell_size_m=cell_size_m,
            duration_s=duration_s,
            fault=fault,
        )
        # Wind rotated CW by k*90 deg => back-rotate CCW by k*90 deg using np.rot90(..., k=k)
        rot_mask = np.rot90(np.asarray(out["burned_mask"], dtype=bool), k=k)
        rot_phi = np.rot90(np.asarray(out["phi"], dtype=np.float64), k=k)

        inter = int(np.sum(ref_mask & rot_mask))
        union = int(np.sum(ref_mask | rot_mask))
        iou = float(inter / union) if union > 0 else 1.0
        phi_diff = float(np.max(np.abs(ref_phi - rot_phi)))
        passed = (iou == 1.0) and (phi_diff <= phi_atol)

        min_iou = min(min_iou, iou)
        max_diff = max(max_diff, phi_diff)
        comparisons.append(
            RotationAngleComparison(
                angle_deg=angle,
                mask_iou=iou,
                max_phi_abs_diff=phi_diff,
                passed=passed,
            )
        )

    all_passed = all(c.passed for c in comparisons)
    status = CheckStatus.PASS if all_passed else CheckStatus.FAIL
    summary = (
        f"4-cardinal wind-rotation symmetry ({fault}): "
        f"{'PASS' if all_passed else 'FAIL'} (min IoU={min_iou:.4f}, "
        f"max |delta phi|={max_diff:.3e} m)."
    )
    return WindRotationSymmetryResult(
        status=status,
        fault_mode=fault,
        fuel_model=fuel_model,
        midflame_wind_mps=midflame_wind_mps,
        min_mask_iou=min_iou,
        max_phi_abs_diff=max_diff,
        comparisons=comparisons,
        summary=summary,
    )


class PhysicsChallengeArm(BaseModel):
    """Combined golden-value and rotation-symmetry outcome for one implementation arm."""

    model_config = ConfigDict(frozen=True)

    arm_name: str
    fault_mode: PhysicsFaultMode
    golden: GoldenPhysicsCheckResult
    rotation: WindRotationSymmetryResult
    overall_status: CheckStatus


class PhysicsChallengeSuiteResult(BaseModel):
    """Paired clean + injected-fault physics verification suite (Plan v4 Sec 3 E6 & Sec 6)."""

    model_config = ConfigDict(frozen=True)

    clean: PhysicsChallengeArm
    fault_speed_unit_mph: PhysicsChallengeArm
    fault_ns_upwind_stencil: PhysicsChallengeArm
    suite_passed: bool
    caveats: list[str] = Field(default_factory=list)


def run_physics_challenge_suite() -> PhysicsChallengeSuiteResult:
    """Execute clean control plus orthogonal speed-unit and N-S stencil fault injections."""

    def _run_arm(arm_name: str, fault: PhysicsFaultMode) -> PhysicsChallengeArm:
        g = check_behave_golden_values(fault=fault)
        r = check_cardinal_wind_rotation_symmetry(fault=fault)
        overall = (
            CheckStatus.PASS
            if (g.status == CheckStatus.PASS and r.status == CheckStatus.PASS)
            else CheckStatus.FAIL
        )
        return PhysicsChallengeArm(
            arm_name=arm_name,
            fault_mode=fault,
            golden=g,
            rotation=r,
            overall_status=overall,
        )

    clean = _run_arm("clean_rothermel_behave", "none")
    mph_fault = _run_arm("injected_fault_speed_unit_mph", "wind_speed_unit_mph")
    stencil_fault = _run_arm("injected_fault_ns_upwind_stencil", "ns_upwind_stencil")

    # Orthogonal detection proof:
    # - clean passes BOTH golden and rotation
    # - mph speed-unit error passes rotation symmetry YET fails Behave golden values
    # - N-S upwind stencil error passes Behave golden values YET fails rotation symmetry
    suite_passed = bool(
        clean.overall_status == CheckStatus.PASS
        and mph_fault.golden.status == CheckStatus.FAIL
        and mph_fault.rotation.status == CheckStatus.PASS
        and mph_fault.overall_status == CheckStatus.FAIL
        and stencil_fault.golden.status == CheckStatus.PASS
        and stencil_fault.rotation.status == CheckStatus.FAIL
        and stencil_fault.overall_status == CheckStatus.FAIL
    )

    return PhysicsChallengeSuiteResult(
        clean=clean,
        fault_speed_unit_mph=mph_fault,
        fault_ns_upwind_stencil=stencil_fault,
        suite_passed=suite_passed,
        caveats=[
            "A correct point calculation or symmetric spread kernel cannot establish operational forecast skill.",
            "Golden references are genuine published USDA FS Anderson (1982, GTR INT-122) table values at 5 mi/h midflame wind, 8% dead moisture, 100% live moisture, 0% slope — never self-referenced or rounded pyrothermel outputs.",
            "Per-case tolerances (6-22% ROS, 6-8% flame length) account for INT-122 integer/1-decimal printed table rounding and 1976-vs-modern Behave C++ formulation updates while still catching mph-vs-m/s unit bugs (~58-77% ROS error) by 3x-12x.",
        ],
    )
