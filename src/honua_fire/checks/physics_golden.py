"""G2 Physical & Reference Checks: USFS Behave Golden Values & 4-Cardinal Wind-Rotation Symmetry.

Implements Plan v4 Section 3 (E6 Reference cases) and Section 6 (Physical and sensor controls):
- Independently sourced USDA Forest Service Anderson (1982, GTR INT-122) reference fuel-model
  table values for **six selected INT-122 cases (exploratory regression check)** at 5 mi/h
  midflame wind, 8% dead fuel moisture, 100% live fuel moisture, 0% slope, with explicit
  ``pint`` units, custom moisture percentages, and per-case tolerances frozen in an
  ``EvaluationContract`` before scoring, cross-checked against USFS Behave C++ via
  ``pyrothermel`` (MIT). A model NEVER serves as its own reference.
- Transparent held-out fuel-model scope diagnostic (FM7, Anderson 1982 INT-122 p. 10)
  published honestly even when it exceeds the 6-case exploratory tolerances.
- Independent absolute Finney (1998, RMRS-RP-4 Eq. 13) length-to-breadth reference checks
  evaluated in m/s before 4-cardinal (0, 90, 180, 270 deg) wind-rotation symmetry checks.
- Paired clean and injected-fault challenges proving two orthogonal failure modes:
  1. Injected speed-unit error (passing m/s directly as mi/h): passes rotational symmetry
     yet FAILS Behave golden-value checks (~58–77% ROS error, >3x–10x outside tolerance).
  2. Injected north-south upwind stencil error: passes point Behave golden-value checks
     yet FAILS 4-cardinal wind-rotation symmetry.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pint
import pyrothermel
from pydantic import BaseModel, ConfigDict, Field, model_validator

from honua_fire.contracts import (
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
    sha256_canonical,
)

UREG = pint.UnitRegistry()

PhysicsFaultMode = Literal["none", "wind_speed_unit_mph", "ns_upwind_stencil"]


ANDERSON_1982_MOISTURE_PCT: tuple[float, float, float, float, float] = (
    8.0,
    8.0,
    8.0,
    100.0,
    100.0,
)

# Distinct Scott & Burgan (D2L2) moisture preset used exclusively by the 2D GR2 rotation
# symmetry benchmark (kept strictly separate from the INT-122 8%/100% surface benchmark).
ROTATION_MOISTURE_PRESET: tuple[int, int] = (2, 2)

E6_REFERENCE_SELECTION_RATIONALE = "six_selected_int122_cases_exploratory_regression"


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

    @model_validator(mode="after")
    def _validate_moisture_and_tolerances(self) -> GoldenReferenceCase:
        has_preset = (
            self.dead_moisture_class is not None or self.live_moisture_class is not None
        )
        custom_vals = (
            self.dead_1h_pct,
            self.dead_10h_pct,
            self.dead_100h_pct,
            self.live_herb_pct,
            self.live_woody_pct,
        )
        has_custom = any(v is not None for v in custom_vals)
        if has_preset and has_custom:
            raise ValueError(
                f"Reference '{self.case_id}' cannot mix moisture preset classes with explicit *_pct percentages."
            )
        if not has_preset and not has_custom:
            raise ValueError(
                f"Reference '{self.case_id}' must specify either a moisture preset or all five *_pct percentages."
            )
        if has_preset and (self.dead_moisture_class is None or self.live_moisture_class is None):
            raise ValueError(
                f"Reference '{self.case_id}' must set both dead_moisture_class and live_moisture_class."
            )
        if has_custom and any(v is None for v in custom_vals):
            raise ValueError(
                f"Reference '{self.case_id}' must set all five explicit *_pct moisture percentages."
            )
        if self.ros_rel_tol <= 0.0 or self.flame_length_rel_tol <= 0.0:
            raise ValueError(
                f"Reference '{self.case_id}' tolerances must be strictly positive."
            )
        return self

    @property
    def midflame_wind_mps(self) -> float:
        return float((self.midflame_wind_mph * UREG("mi / hour")).to("m / s").magnitude)

    @property
    def expected_ros_mps(self) -> float:
        return float((self.expected_ros_ch_per_h * UREG("chain / hour")).to("m / s").magnitude)

    @property
    def expected_flame_length_m(self) -> float:
        return float((self.expected_flame_length_ft * UREG("ft")).to("m").magnitude)

    def to_contract_spec(self) -> dict[str, Any]:
        """Return canonical scoring specification for immutable EvaluationContract hashing."""
        return {
            "case_id": self.case_id,
            "source_citation": self.source_citation,
            "fuel_model": self.fuel_model,
            "units": {
                "midflame_wind": "mi/h -> m/s",
                "slope": "deg",
                "moisture": "percent" if self.dead_1h_pct is not None else "preset_class",
                "ros": "chain/h -> m/s",
                "flame_length": "ft -> m",
            },
            "conditions": {
                "dead_moisture_class": self.dead_moisture_class,
                "live_moisture_class": self.live_moisture_class,
                "dead_1h_pct": self.dead_1h_pct,
                "dead_10h_pct": self.dead_10h_pct,
                "dead_100h_pct": self.dead_100h_pct,
                "live_herb_pct": self.live_herb_pct,
                "live_woody_pct": self.live_woody_pct,
                "midflame_wind_mph": self.midflame_wind_mph,
                "midflame_wind_mps": round(self.midflame_wind_mps, 8),
                "slope_deg": self.slope_deg,
            },
            "expected": {
                "ros_ch_per_h": self.expected_ros_ch_per_h,
                "ros_mps": round(self.expected_ros_mps, 8),
                "flame_length_ft": self.expected_flame_length_ft,
                "flame_length_m": round(self.expected_flame_length_m, 8),
            },
            "tolerances": {
                "ros_rel_tol": self.ros_rel_tol,
                "flame_length_rel_tol": self.flame_length_rel_tol,
            },
        }

    @classmethod
    def from_contract_spec(cls, raw: dict[str, Any]) -> GoldenReferenceCase:
        """Reconstruct and validate a GoldenReferenceCase from its canonical contract payload."""
        if not isinstance(raw, dict):
            raise ValueError("GoldenReferenceCase contract spec must be a mapping.")
        cond = raw.get("conditions")
        exp = raw.get("expected")
        tol = raw.get("tolerances")
        if not isinstance(cond, dict) or not isinstance(exp, dict) or not isinstance(tol, dict):
            raise ValueError(
                f"GoldenReferenceCase contract spec '{raw.get('case_id', '<unknown>')}' "
                "must contain 'conditions', 'expected', and 'tolerances' mappings."
            )
        case = cls(
            case_id=str(raw["case_id"]),
            source_citation=str(raw["source_citation"]),
            fuel_model=str(raw["fuel_model"]),
            dead_moisture_class=cond.get("dead_moisture_class"),
            live_moisture_class=cond.get("live_moisture_class"),
            dead_1h_pct=cond.get("dead_1h_pct"),
            dead_10h_pct=cond.get("dead_10h_pct"),
            dead_100h_pct=cond.get("dead_100h_pct"),
            live_herb_pct=cond.get("live_herb_pct"),
            live_woody_pct=cond.get("live_woody_pct"),
            midflame_wind_mph=float(cond["midflame_wind_mph"]),
            slope_deg=float(cond.get("slope_deg", 0.0)),
            expected_ros_ch_per_h=float(exp["ros_ch_per_h"]),
            expected_flame_length_ft=float(exp["flame_length_ft"]),
            ros_rel_tol=float(tol["ros_rel_tol"]),
            flame_length_rel_tol=float(tol["flame_length_rel_tol"]),
            tolerance_note=str(raw.get("tolerance_note", "")),
        )
        if "midflame_wind_mps" in cond and not math.isclose(
            float(cond["midflame_wind_mps"]),
            round(case.midflame_wind_mps, 8),
            rel_tol=0.0,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"Contract spec '{case.case_id}' has inconsistent midflame_wind_mps."
            )
        if "ros_mps" in exp and not math.isclose(
            float(exp["ros_mps"]),
            round(case.expected_ros_mps, 8),
            rel_tol=0.0,
            abs_tol=1e-7,
        ):
            raise ValueError(f"Contract spec '{case.case_id}' has inconsistent expected.ros_mps.")
        if "flame_length_m" in exp and not math.isclose(
            float(exp["flame_length_m"]),
            round(case.expected_flame_length_m, 8),
            rel_tol=0.0,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"Contract spec '{case.case_id}' has inconsistent expected.flame_length_m."
            )
        return case


# Six selected INT-122 cases (exploratory regression check) from Anderson (1982),
# "Aids to Determining Fuel Models for Estimating Fire Behavior", USDA FS General
# Technical Report INT-122 (pp. 4-13), evaluated at the published benchmark conditions:
# 5 mi/h effective midflame wind, 8% dead fuel moisture (1h/10h/100h), 100% live fuel
# moisture (herbaceous/woody), and 0% flat slope.
#
# Tolerance note: INT-122 establishes the historical printed targets (rounded to integers
# or 1 decimal place from 1976 Albini fire-behavior nomograms / FORTRAN runs), NOT the
# project's acceptance limits. The per-case tolerances (6-22% ROS, 6-8% flame length) and
# 15% aggregate margin are exploratory regression tolerances chosen to accommodate
# 1976-vs-modern Behave C++ formulation differences while still catching mph-vs-m/s
# wind-speed unit errors (~58-77% ROS error, 3x-12x outside every per-case tolerance).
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

# Transparent held-out fuel-model scope diagnostic (Anderson 1982, INT-122 p. 10, shrub group).
# Evaluated under identical benchmark conditions (5 mi/h, 8% dead, 100% live, 0% slope) and
# published honestly even though pyrothermel diverges by +30.61% ROS / +11.63% flame length,
# exceeding the widest selected 6-case tolerances (22% ROS / 8% flame length).
BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES: tuple[GoldenReferenceCase, ...] = (
    GoldenReferenceCase(
        case_id="anderson1982_fm7_int122_held_out",
        source_citation=(
            "Anderson (1982, USDA FS GTR INT-122, p. 10) Model 7 (Southern rough) "
            "@ 5 mph, 8% dead, 100% live, 0% slope [held-out diagnostic]"
        ),
        fuel_model="7",
        dead_1h_pct=8.0,
        dead_10h_pct=8.0,
        dead_100h_pct=8.0,
        live_herb_pct=100.0,
        live_woody_pct=100.0,
        midflame_wind_mph=5.0,
        slope_deg=0.0,
        expected_ros_ch_per_h=20.0,
        expected_flame_length_ft=5.0,
        ros_rel_tol=0.22,
        flame_length_rel_tol=0.08,
        tolerance_note=(
            "Held-out INT-122 shrub-group diagnostic: INT-122 p. 10 reports 20 ch/h, 5 ft vs "
            "Behave C++ 26.12 ch/h, 5.58 ft (+30.61% ROS / +11.63% FL), exceeding the widest "
            "6-case exploratory tolerances (22% ROS / 8% FL)."
        ),
    ),
)


class FinneyLBReferenceCase(BaseModel):
    """Independent absolute reference point for Finney (1998, RMRS-RP-4 Eq. 13) in m/s."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    midflame_wind_mps: float
    expected_lb: float
    abs_tol: float = 1e-4
    note: str = ""

    def to_contract_spec(self) -> dict[str, Any]:
        """Return canonical Finney Eq. 13 reference payload for contract hashing."""
        return {
            "case_id": self.case_id,
            "midflame_wind_mps": self.midflame_wind_mps,
            "expected_lb": self.expected_lb,
            "abs_tol": self.abs_tol,
        }

    @classmethod
    def from_contract_spec(cls, raw: dict[str, Any]) -> FinneyLBReferenceCase:
        """Reconstruct a FinneyLBReferenceCase from its canonical contract payload."""
        if not isinstance(raw, dict):
            raise ValueError("FinneyLBReferenceCase contract spec must be a mapping.")
        return cls(
            case_id=str(raw["case_id"]),
            midflame_wind_mps=float(raw["midflame_wind_mps"]),
            expected_lb=float(raw["expected_lb"]),
            abs_tol=float(raw["abs_tol"]),
            note=str(raw.get("note", "")),
        )


# Independent absolute evaluations of Finney (1998, RMRS-RP-4 Eq. 13, p. 7):
#   LB(U) = clip(0.936 * exp(0.2566 * U) + 0.461 * exp(-0.1548 * U) - 0.397, 1.0, 8.0)
# where U is effective midflame windspeed in m/s (NOT mi/h).
FINNEY_EQ13_LB_REFERENCES: tuple[FinneyLBReferenceCase, ...] = (
    FinneyLBReferenceCase(
        case_id="finney_eq13_calm_0mps",
        midflame_wind_mps=0.0,
        expected_lb=1.0,
        abs_tol=1e-9,
        note="Calm wind U = 0 m/s produces circular fire LB = 1.0.",
    ),
    FinneyLBReferenceCase(
        case_id="finney_eq13_5mph_2p2352mps",
        midflame_wind_mps=2.2352,
        expected_lb=1.590151,
        abs_tol=1e-5,
        note="Flat-grid test wind U = 2.2352 m/s (5 mi/h) yields LB = 1.59015 (not 3.19217 from mph bug).",
    ),
    FinneyLBReferenceCase(
        case_id="finney_eq13_5p0mps",
        midflame_wind_mps=5.0,
        expected_lb=3.192166,
        abs_tol=1e-5,
        note="Moderate wind U = 5.0 m/s yields LB = 3.19217.",
    ),
    FinneyLBReferenceCase(
        case_id="finney_eq13_10p0mps_cap",
        midflame_wind_mps=10.0,
        expected_lb=8.0,
        abs_tol=1e-9,
        note="High wind U = 10.0 m/s hits the stability cap LB = 8.0.",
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
    """Resolve moisture scenario cleanly: either a preset OR complete explicit percentages.

    Rejects mixed preset + explicit percentage inputs (RH-13) and partial specifications.
    When neither preset nor explicit percentages are provided (omitted or all None), uses the
    single documented Anderson (1982) INT-122 default (8/8/8/100/100%).
    """
    has_preset = (dead_moisture_class is not None) or (live_moisture_class is not None)
    custom_vals = (dead_1h_pct, dead_10h_pct, dead_100h_pct, live_herb_pct, live_woody_pct)
    has_custom = any(v is not None for v in custom_vals)

    if has_preset and has_custom:
        raise ValueError(
            "Cannot mix moisture preset classes (dead_moisture_class/live_moisture_class) "
            "with explicit *_pct moisture percentages. Provide either a preset OR all five *_pct values."
        )
    if has_custom:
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
    if has_preset:
        if dead_moisture_class is None or live_moisture_class is None:
            raise ValueError(
                "Provide both dead_moisture_class and live_moisture_class when using a moisture preset."
            )
        return pyrothermel.MoistureScenario.from_existing(dead_moisture_class, live_moisture_class)

    # Single consistent default for both omitted args and explicit (None, None):
    # Anderson (1982) INT-122 standard 8% dead / 100% live moisture scenario.
    d1, d10, d100, lh, lw = ANDERSON_1982_MOISTURE_PCT
    return pyrothermel.MoistureScenario(d1 / 100.0, d10 / 100.0, d100 / 100.0, lh / 100.0, lw / 100.0)


def evaluate_behave_surface_point(
    fuel_model: str,
    *,
    midflame_wind_mps: float,
    dead_moisture_class: int | None = None,
    live_moisture_class: int | None = None,
    dead_1h_pct: float | None = None,
    dead_10h_pct: float | None = None,
    dead_100h_pct: float | None = None,
    live_herb_pct: float | None = None,
    live_woody_pct: float | None = None,
    slope_deg: float = 0.0,
    fault: PhysicsFaultMode = "none",
) -> dict[str, float]:
    """Compute surface fire ROS (m/s) and flame length (m) using USFS Behave via pyrothermel.

    Accepts either a validated Scott & Burgan moisture preset (``dead_moisture_class`` +
    ``live_moisture_class``) OR complete explicit moisture percentages (``dead_1h_pct``,
    ``dead_10h_pct``, ``dead_100h_pct``, ``live_herb_pct``, ``live_woody_pct``). Mixing
    presets with explicit percentages raises ``ValueError``. When all moisture arguments are
    omitted or ``None``, consistently uses the Anderson (1982) INT-122 8%/100% scenario.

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
    """Finney (1998, RMRS-RP-4 Eq. 13, p. 7) elliptical fire length-to-breadth ratio LB(U_mps).

    Finney Eq. 13 takes effective midflame windspeed ``U`` in **m/s** (not mi/h),
    capped at 8.0 for numerical stability.
    """
    u_mps = float(midflame_wind_mps)
    if u_mps < 0.0:
        raise ValueError(f"midflame_wind_mps must be non-negative, got {u_mps}.")
    lb = 0.936 * np.exp(0.2566 * u_mps) + 0.461 * np.exp(-0.1548 * u_mps) - 0.397
    return float(np.clip(lb, 1.0, 8.0))


_finney_length_to_breadth = anderson_length_to_breadth


class FinneyLBCaseOutcome(BaseModel):
    """Per-point verification of Finney (1998) Eq. 13 length-to-breadth ratio in m/s."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    midflame_wind_mps: float
    expected_lb: float
    observed_lb: float
    abs_error: float
    abs_tol: float
    passed: bool


class FinneyLengthToBreadthCheckResult(BaseModel):
    """Independent absolute Finney (1998) Eq. 13 length-to-breadth verification result."""

    model_config = ConfigDict(frozen=True)

    status: CheckStatus
    wind_unit: str = "m/s"
    n_cases: int
    n_passed: int
    max_abs_error: float
    cases: list[FinneyLBCaseOutcome]
    summary: str

    def to_check_result(self, check_id: str = "g2_physics_finney_eq13_lb") -> CheckResult:
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.G2_PHYSICS,
            status=self.status,
            severity=CheckSeverity.REQUIRED,
            reason=self.summary,
            details={
                "wind_unit": self.wind_unit,
                "n_cases": self.n_cases,
                "n_passed": self.n_passed,
                "max_abs_error": self.max_abs_error,
            },
        )


def check_finney_length_to_breadth(
    *,
    references: tuple[FinneyLBReferenceCase, ...] = FINNEY_EQ13_LB_REFERENCES,
    lb_fn: Callable[[float], float] = anderson_length_to_breadth,
) -> FinneyLengthToBreadthCheckResult:
    """Verify Finney (1998, RMRS-RP-4 Eq. 13) absolute L/B values in m/s before symmetry checks."""
    if len(references) == 0:
        return FinneyLengthToBreadthCheckResult(
            status=CheckStatus.FAIL,
            n_cases=0,
            n_passed=0,
            max_abs_error=0.0,
            cases=[],
            summary="Finney Eq. 13 L/B reference check: FAIL — empty reference set (0/0 cannot pass).",
        )

    outcomes: list[FinneyLBCaseOutcome] = []
    max_err = 0.0
    for ref in references:
        obs = float(lb_fn(ref.midflame_wind_mps))
        err = abs(obs - ref.expected_lb)
        max_err = max(max_err, err)
        outcomes.append(
            FinneyLBCaseOutcome(
                case_id=ref.case_id,
                midflame_wind_mps=ref.midflame_wind_mps,
                expected_lb=ref.expected_lb,
                observed_lb=obs,
                abs_error=err,
                abs_tol=ref.abs_tol,
                passed=err <= ref.abs_tol,
            )
        )
    n_passed = sum(1 for c in outcomes if c.passed)
    all_passed = n_passed == len(outcomes)
    return FinneyLengthToBreadthCheckResult(
        status=CheckStatus.PASS if all_passed else CheckStatus.FAIL,
        n_cases=len(outcomes),
        n_passed=n_passed,
        max_abs_error=max_err,
        cases=outcomes,
        summary=(
            f"Finney Eq. 13 L/B check (m/s): {n_passed}/{len(outcomes)} passed "
            f"(max abs err={max_err:.3e})."
        ),
    )


def simulate_symmetric_spread_2d(
    *,
    wind_direction_deg: float,
    midflame_wind_mps: float = 2.2352,
    fuel_model: str = "GR2",
    dead_moisture_class: int = ROTATION_MOISTURE_PRESET[0],
    live_moisture_class: int = ROTATION_MOISTURE_PRESET[1],
    grid_size: int = 51,
    cell_size_m: float = 20.0,
    duration_s: float = 360.0,
    fault: PhysicsFaultMode = "none",
) -> dict[str, np.ndarray | float]:
    """Deterministic 2D upwind advection-propagation spread on a symmetric flat grid.

    Uses the explicit Scott & Burgan rotation moisture preset (default D2L2) rather than
    implicit moisture defaults, and evaluates Finney (1998) Eq. 13 directly in m/s.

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
        dead_moisture_class=dead_moisture_class,
        live_moisture_class=live_moisture_class,
        fault=fault,
    )
    ros_head = pt["ros_mps"]
    eff_wind_mps = (
        midflame_wind_mps
        if fault != "wind_speed_unit_mph"
        else float((midflame_wind_mps * UREG("mi / hour")).to("m / s").magnitude)
    )
    lb = anderson_length_to_breadth(eff_wind_mps)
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
        "length_to_breadth": lb,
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
    ros_signed_rel_error: float = 0.0
    ros_rel_tol: float = 0.06
    expected_flame_length_m: float
    observed_flame_length_m: float
    flame_length_rel_error: float
    flame_length_signed_rel_error: float = 0.0
    flame_length_rel_tol: float = 0.06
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

    def to_check_result(
        self,
        check_id: str = "g2_physics_behave_golden",
        *,
        severity: CheckSeverity = CheckSeverity.REQUIRED,
    ) -> CheckResult:
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.G2_PHYSICS,
            status=self.status,
            severity=severity,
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
    """Validate candidate surface-fire physics against selected INT-122 reference cases.

    Fails closed on an empty reference set (0/0 never passes).
    """
    if len(references) == 0:
        return GoldenPhysicsCheckResult(
            status=CheckStatus.FAIL,
            fault_mode=fault,
            n_cases=0,
            n_passed=0,
            max_ros_rel_error=0.0,
            max_flame_length_rel_error=0.0,
            cases=[],
            summary=(
                f"Behave golden-value check ({fault}): FAIL — empty reference set (0/0 cannot pass)."
            ),
        )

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
        ros_signed = (obs_ros - ref.expected_ros_mps) / max(ref.expected_ros_mps, 1e-12)
        fl_signed = (obs_fl - ref.expected_flame_length_m) / max(ref.expected_flame_length_m, 1e-12)
        ros_err = abs(ros_signed)
        fl_err = abs(fl_signed)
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
                ros_signed_rel_error=ros_signed,
                ros_rel_tol=ref.ros_rel_tol,
                expected_flame_length_m=ref.expected_flame_length_m,
                observed_flame_length_m=obs_fl,
                flame_length_rel_error=fl_err,
                flame_length_signed_rel_error=fl_signed,
                flame_length_rel_tol=ref.flame_length_rel_tol,
                passed=passed,
            )
        )

    n_passed = sum(1 for c in outcomes if c.passed)
    all_passed = n_passed == len(outcomes)
    status = CheckStatus.PASS if all_passed else CheckStatus.FAIL
    summary = (
        f"Behave golden-value check ({fault}; six selected INT-122 cases exploratory regression): "
        f"{n_passed}/{len(outcomes)} passed "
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


def check_behave_held_out_diagnostics(
    *,
    references: tuple[GoldenReferenceCase, ...] = BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES,
    evaluator: Callable[..., dict[str, float]] = evaluate_behave_surface_point,
    fault: PhysicsFaultMode = "none",
) -> GoldenPhysicsCheckResult:
    """Evaluate held-out INT-122 fuel-model diagnostics (e.g. FM7) and publish honestly even on failure."""
    if len(references) == 0:
        return GoldenPhysicsCheckResult(
            status=CheckStatus.NOT_APPLICABLE,
            fault_mode=fault,
            n_cases=0,
            n_passed=0,
            max_ros_rel_error=0.0,
            max_flame_length_rel_error=0.0,
            cases=[],
            summary=(
                f"Held-out INT-122 fuel-model diagnostic ({fault}): NOT_APPLICABLE — "
                "no held-out diagnostic cases specified in contract (0 cases)."
            ),
        )
    res = check_behave_golden_values(references=references, evaluator=evaluator, fault=fault)
    if res.cases:
        c = res.cases[0]
        summary = (
            f"Held-out INT-122 fuel-model diagnostic ({c.case_id}, {fault}): "
            f"{res.n_passed}/{res.n_cases} passed "
            f"(ROS {100.0 * c.ros_signed_rel_error:+.2f}% vs tol {100.0 * c.ros_rel_tol:.0f}%, "
            f"FL {100.0 * c.flame_length_signed_rel_error:+.2f}% vs tol {100.0 * c.flame_length_rel_tol:.0f}%)."
        )
        return res.model_copy(update={"summary": summary})
    return res


def _active_golden_references() -> tuple[GoldenReferenceCase, ...]:
    """Return active default golden references (honoring kwdefault patches in verification probes)."""
    kwdefaults = check_behave_golden_values.__kwdefaults__ or {}
    refs = kwdefaults.get("references", BEHAVE_GOLDEN_REFERENCES)
    return tuple(refs)


class E6RotationSpec(BaseModel):
    """Typed rotation symmetry & Finney Eq. 13 benchmark configuration."""

    model_config = ConfigDict(frozen=True)

    fuel_model: str = "GR2"
    midflame_wind_mps: float = 2.2352
    dead_moisture_class: int = ROTATION_MOISTURE_PRESET[0]
    live_moisture_class: int = ROTATION_MOISTURE_PRESET[1]
    grid_size: int = 51
    cell_size_m: float = 20.0
    duration_s: float = 360.0
    angles_deg: tuple[int, ...] = (0, 90, 180, 270)
    phi_atol: float = 1e-6
    min_rotation_iou: float = 1.0
    finney_eq13_wind_unit: str = "m/s"
    finney_lb_references: tuple[FinneyLBReferenceCase, ...] = FINNEY_EQ13_LB_REFERENCES

    @model_validator(mode="after")
    def _validate_rotation_spec(self) -> E6RotationSpec:
        if self.midflame_wind_mps < 0.0:
            raise ValueError("rotation.midflame_wind_mps must be non-negative.")
        if self.grid_size < 3 or self.grid_size % 2 == 0:
            raise ValueError("rotation.grid_size must be an odd integer >= 3.")
        if self.cell_size_m <= 0.0:
            raise ValueError("rotation.cell_size_m must be strictly positive.")
        if self.duration_s <= 0.0:
            raise ValueError("rotation.duration_s must be strictly positive.")
        if self.phi_atol < 0.0:
            raise ValueError("rotation.phi_atol must be non-negative.")
        if not (0.0 < self.min_rotation_iou <= 1.0):
            raise ValueError("rotation.min_rotation_iou must be in (0, 1].")
        if tuple(self.angles_deg) != (0, 90, 180, 270):
            raise ValueError("rotation.angles_deg must be (0, 90, 180, 270) for 4-cardinal symmetry.")
        if self.finney_eq13_wind_unit != "m/s":
            raise ValueError(
                f"rotation.finney_eq13_wind_unit must be 'm/s', got {self.finney_eq13_wind_unit!r}."
            )
        if len(self.finney_lb_references) == 0:
            raise ValueError("rotation.finney_lb_references cannot be empty.")
        return self

    def to_contract_spec(self) -> dict[str, Any]:
        """Return canonical rotation & Finney Eq. 13 dict for EvaluationContract hashing."""
        return {
            "fuel_model": self.fuel_model,
            "midflame_wind_mps": self.midflame_wind_mps,
            "moisture_preset": {
                "dead_moisture_class": self.dead_moisture_class,
                "live_moisture_class": self.live_moisture_class,
            },
            "grid_size": self.grid_size,
            "cell_size_m": self.cell_size_m,
            "duration_s": self.duration_s,
            "angles_deg": list(self.angles_deg),
            "phi_atol": self.phi_atol,
            "min_rotation_iou": self.min_rotation_iou,
            "finney_eq13_wind_unit": self.finney_eq13_wind_unit,
            "finney_lb_references": [c.to_contract_spec() for c in self.finney_lb_references],
        }

    @classmethod
    def from_contract_spec(cls, raw: dict[str, Any]) -> E6RotationSpec:
        """Reconstruct and validate E6RotationSpec from an EvaluationContract payload."""
        if not isinstance(raw, dict):
            raise ValueError("E6 contract rotation specification must be a mapping.")
        moisture = raw.get("moisture_preset")
        if not isinstance(moisture, dict):
            raise ValueError("E6 contract rotation specification missing 'moisture_preset' mapping.")
        raw_lb = raw.get("finney_lb_references")
        if not isinstance(raw_lb, list) or len(raw_lb) == 0:
            raise ValueError(
                "E6 contract rotation specification missing non-empty 'finney_lb_references'."
            )
        return cls(
            fuel_model=str(raw["fuel_model"]),
            midflame_wind_mps=float(raw["midflame_wind_mps"]),
            dead_moisture_class=int(moisture["dead_moisture_class"]),
            live_moisture_class=int(moisture["live_moisture_class"]),
            grid_size=int(raw["grid_size"]),
            cell_size_m=float(raw["cell_size_m"]),
            duration_s=float(raw["duration_s"]),
            angles_deg=tuple(int(a) for a in raw["angles_deg"]),
            phi_atol=float(raw["phi_atol"]),
            min_rotation_iou=float(raw["min_rotation_iou"]),
            finney_eq13_wind_unit=str(raw["finney_eq13_wind_unit"]),
            finney_lb_references=tuple(
                FinneyLBReferenceCase.from_contract_spec(item) for item in raw_lb
            ),
        )


class E6PhysicsSpec(BaseModel):
    """Single typed E6 physics specification used for BOTH contract hashing AND execution."""

    model_config = ConfigDict(frozen=True)

    references: tuple[GoldenReferenceCase, ...] = BEHAVE_GOLDEN_REFERENCES
    held_out_references: tuple[GoldenReferenceCase, ...] = BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES
    rotation: E6RotationSpec = Field(default_factory=E6RotationSpec)
    comparator_id: str = "pinned_behave_reference_values"
    selection_rationale: str = E6_REFERENCE_SELECTION_RATIONALE
    equivalence_margin: float = 0.15
    n_bootstrap: int = 1000
    seed: int = 20261213
    min_independent_units: int = 5

    @model_validator(mode="after")
    def _validate_spec(self) -> E6PhysicsSpec:
        if len(self.references) == 0:
            raise ValueError("Cannot build E6 reference contract from an empty reference list.")
        if self.equivalence_margin <= 0.0:
            raise ValueError("equivalence_margin must be strictly positive.")
        if self.n_bootstrap < 1:
            raise ValueError("n_bootstrap must be >= 1.")
        if self.min_independent_units < 1:
            raise ValueError("min_independent_units must be >= 1.")
        case_ids = [ref.case_id for ref in self.references]
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("E6PhysicsSpec.references must have unique case_id values.")
        return self

    def to_truth_payload(self) -> dict[str, Any]:
        """Return canonical truth payload hashed into EvaluationContract.population.truth_hash."""
        return {
            "selection_rationale": self.selection_rationale,
            "cases": [ref.to_contract_spec() for ref in self.references],
            "held_out_diagnostics": [ref.to_contract_spec() for ref in self.held_out_references],
            "rotation": self.rotation.to_contract_spec(),
            "aggregate_statistic": {
                "metric_version": "behave_ros_relative_error",
                "aggregation": "equal_case_mean",
                "n_bootstrap": self.n_bootstrap,
                "seed": self.seed,
                "equivalence_margin": self.equivalence_margin,
            },
        }

    def truth_hash(self) -> str:
        """Canonical SHA-256 of the frozen E6 physics scoring specification."""
        return sha256_canonical(self.to_truth_payload())

    def canonical_scoring_dict(self) -> dict[str, Any]:
        """Canonical scoring-only representation (excludes cosmetic prose notes)."""
        return {
            **self.to_truth_payload(),
            "comparator_id": self.comparator_id,
            "min_independent_units": self.min_independent_units,
        }

    def to_contract(
        self,
        *,
        candidate_features: dict[str, Any] | None = None,
    ) -> EvaluationContract:
        """Serialize this typed E6PhysicsSpec into an immutable EvaluationContract."""
        case_ids = tuple(ref.case_id for ref in self.references)
        truth_payload = self.to_truth_payload()
        per_case_tolerances = {
            ref.case_id: {
                "ros_rel_tol": ref.ros_rel_tol,
                "flame_length_rel_tol": ref.flame_length_rel_tol,
            }
            for ref in self.references
        }
        return EvaluationContract(
            contract_id="e6.reference.behave_golden_and_rotation.v2",
            study_id="E6",
            population=PopulationContract(
                task="fire_spread_physics",
                endpoint="behave_ros_and_4cardinal_rotation_symmetry",
                label_version="usfs_anderson1982_int122_table_v1",
                ordered_unit_ids=case_ids,
                truth_hash=sha256_canonical(truth_payload),
                eligible_roster=case_ids,
                exclusions={
                    "held_out_diagnostic_cases": ",".join(
                        ref.case_id for ref in self.held_out_references
                    )
                    or "none"
                },
                missing_data_rules=f"all_{len(case_ids)}_selected_int122_fuel_models_evaluated_fail_closed_on_empty",
                coverage_policy=self.selection_rationale,
            ),
            time_and_geography=TimeAndGeographyContract(
                scenario="independent_behave_golden_and_rotation_symmetry",
                prediction_origin_per_unit="deterministic_physics_benchmark",
                cutoff="deterministic_physics_benchmark",
                horizon=f"static_point_and_{int(self.rotation.duration_s)}s_symmetric_grid",
                product_vintage="pyrothermel_usfs_behave_cpp_and_2d_upwind_finney_eq13_mps",
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                folds=f"{len(case_ids)}_selected_anderson1982_int122_cases_plus_4cardinal_rotations",
                incident_groups=case_ids,
                spatial_buffers=f"synthetic_symmetric_{self.rotation.grid_size}x{self.rotation.grid_size}_grid",
            ),
            decision=DecisionContract(
                comparator_id=self.comparator_id,
                comparator_version="anderson1982_int122_8pct_dead_100pct_live_5mph",
                operating_budget="exploratory_per_case_tolerances_and_mean_equivalence_margin",
                tie_rule="deterministic_case_id_order",
                thresholds={
                    "selection_rationale": self.selection_rationale,
                    "per_case_tolerances": per_case_tolerances,
                    "case_specifications": truth_payload["cases"],
                    "held_out_diagnostic_specifications": truth_payload["held_out_diagnostics"],
                    "max_case_ros_rel_tol": max(ref.ros_rel_tol for ref in self.references),
                    "max_case_flame_length_rel_tol": max(
                        ref.flame_length_rel_tol for ref in self.references
                    ),
                    "mean_ros_equivalence_margin": self.equivalence_margin,
                    "n_bootstrap": self.n_bootstrap,
                    "min_rotation_iou": self.rotation.min_rotation_iou,
                    "rotation": truth_payload["rotation"],
                },
                minimum_meaningful_effect=0.0,
            ),
            inference=InferenceContract(
                metric_version="behave_ros_relative_error",
                units="relative_error",
                direction=MetricDirection.LOWER_IS_BETTER,
                weights="equal_case",
                aggregation="equal_case_mean",
                resampling_unit="fuel_model_case",
                n_bootstrap=self.n_bootstrap,
                seed=self.seed,
                interval_method="paired_cluster_bootstrap",
                test_family="equivalence",
                equivalence_margin=self.equivalence_margin,
                minimum_independent_units=self.min_independent_units,
            ),
            validity=ValidityContract(
                required_checks=(
                    "g1_inputs_units_and_rights",
                    "g2_physics_finney_eq13_lb",
                    "g2_physics_behave_golden",
                    "g2_physics_wind_rotation_symmetry",
                    "g5_comparison_orthogonal_fault_detection",
                ),
                required_evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
                study_status=StudyStatus.EXPLORATORY,
            ),
            candidate_features=candidate_features
            or {"implementation": "pyrothermel_and_2d_upwind_stencil"},
        )

    @classmethod
    def from_contract(cls, contract: EvaluationContract) -> E6PhysicsSpec:
        """Decode and validate an E6PhysicsSpec directly from an EvaluationContract (fail closed)."""
        thresholds = contract.decision.thresholds
        if not isinstance(thresholds, dict):
            raise ValueError("E6 reference contract missing decision.thresholds mapping.")

        raw_cases = thresholds.get("case_specifications")
        if not isinstance(raw_cases, list) or len(raw_cases) == 0:
            raise ValueError(
                "E6 reference contract missing non-empty decision.thresholds['case_specifications']."
            )
        raw_held_out = thresholds.get("held_out_diagnostic_specifications")
        if not isinstance(raw_held_out, list):
            raise ValueError(
                "E6 reference contract missing decision.thresholds['held_out_diagnostic_specifications']."
            )
        raw_rotation = thresholds.get("rotation")
        if not isinstance(raw_rotation, dict):
            raise ValueError("E6 reference contract missing decision.thresholds['rotation'].")

        references = tuple(GoldenReferenceCase.from_contract_spec(item) for item in raw_cases)
        held_out_refs = tuple(
            GoldenReferenceCase.from_contract_spec(item) for item in raw_held_out
        )
        rotation = E6RotationSpec.from_contract_spec(raw_rotation)
        selection_rationale = str(
            thresholds.get("selection_rationale") or contract.population.coverage_policy
        )
        eq_margin_raw = (
            contract.inference.equivalence_margin
            if contract.inference.equivalence_margin is not None
            else thresholds.get("mean_ros_equivalence_margin")
        )
        if eq_margin_raw is None:
            raise ValueError("E6 reference contract missing equivalence_margin.")
        spec = cls(
            references=references,
            held_out_references=held_out_refs,
            rotation=rotation,
            comparator_id=str(contract.decision.comparator_id),
            selection_rationale=selection_rationale,
            equivalence_margin=float(eq_margin_raw),
            n_bootstrap=int(thresholds["n_bootstrap"]),
            seed=int(contract.inference.seed),
            min_independent_units=int(contract.inference.minimum_independent_units),
        )
        _validate_contract_matches_spec(contract, spec)
        return spec


def _validate_contract_matches_spec(contract: EvaluationContract, spec: E6PhysicsSpec) -> None:
    """Verify internal consistency between an EvaluationContract and its decoded E6PhysicsSpec."""
    thresholds = contract.decision.thresholds
    expected_ids = tuple(ref.case_id for ref in spec.references)
    if tuple(contract.population.ordered_unit_ids) != expected_ids:
        raise ValueError(
            "E6 reference contract population.ordered_unit_ids does not match case_specifications."
        )
    if contract.population.truth_hash != spec.truth_hash():
        raise ValueError(
            "E6 reference contract population.truth_hash does not match canonical E6PhysicsSpec digest."
        )
    if contract.population.coverage_policy != spec.selection_rationale:
        raise ValueError(
            "E6 reference contract population.coverage_policy conflicts with selection_rationale."
        )
    expected_tols = {
        ref.case_id: {
            "ros_rel_tol": ref.ros_rel_tol,
            "flame_length_rel_tol": ref.flame_length_rel_tol,
        }
        for ref in spec.references
    }
    if thresholds.get("per_case_tolerances") != expected_tols:
        raise ValueError(
            "E6 reference contract decision.thresholds['per_case_tolerances'] conflicts with case_specifications."
        )
    if "mean_ros_equivalence_margin" in thresholds and not math.isclose(
        float(thresholds["mean_ros_equivalence_margin"]),
        spec.equivalence_margin,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "E6 reference contract mean_ros_equivalence_margin conflicts with inference.equivalence_margin."
        )
    if "min_rotation_iou" in thresholds and not math.isclose(
        float(thresholds["min_rotation_iou"]),
        spec.rotation.min_rotation_iou,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "E6 reference contract min_rotation_iou conflicts with rotation.min_rotation_iou."
        )
    if int(contract.inference.n_bootstrap) != spec.n_bootstrap:
        raise ValueError(
            "E6 reference contract inference.n_bootstrap conflicts with decision.thresholds['n_bootstrap']."
        )


def extract_e6_physics_spec(contract: EvaluationContract) -> E6PhysicsSpec:
    """Decode and validate the single typed E6PhysicsSpec embedded in an EvaluationContract."""
    return E6PhysicsSpec.from_contract(contract)


def _assert_no_e6_spec_conflicts(
    spec: E6PhysicsSpec,
    *,
    source_label: str,
    references: tuple[GoldenReferenceCase, ...] | None = None,
    comparator_id: str | None = None,
    selection_rationale: str | None = None,
    equivalence_margin: float | None = None,
    n_bootstrap: int | None = None,
    seed: int | None = None,
    min_independent_units: int | None = None,
    rotation_fuel_model: str | None = None,
    rotation_midflame_wind_mps: float | None = None,
    rotation_moisture_preset: tuple[int, int] | None = None,
    rotation_grid_size: int | None = None,
    rotation_cell_size_m: float | None = None,
    rotation_duration_s: float | None = None,
    rotation_phi_atol: float | None = None,
    rotation_min_iou: float | None = None,
    held_out_references: tuple[GoldenReferenceCase, ...] | None = None,
    finney_lb_references: tuple[FinneyLBReferenceCase, ...] | None = None,
) -> None:
    """Raise ValueError immediately if any explicit override conflicts with the frozen E6PhysicsSpec."""
    conflicts: list[str] = []
    seq_checks: tuple[tuple[str, Any, Any], ...] = (
        ("references", references, spec.references),
        ("held_out_references", held_out_references, spec.held_out_references),
        ("finney_lb_references", finney_lb_references, spec.rotation.finney_lb_references),
    )
    for label, provided, expected in seq_checks:
        if provided is not None and [x.to_contract_spec() for x in tuple(provided)] != [
            x.to_contract_spec() for x in expected
        ]:
            conflicts.append(label)

    exact_checks: tuple[tuple[str, Any, Any], ...] = (
        ("comparator_id", comparator_id, spec.comparator_id),
        ("selection_rationale", selection_rationale, spec.selection_rationale),
        ("n_bootstrap", n_bootstrap, spec.n_bootstrap),
        ("seed", seed, spec.seed),
        ("min_independent_units", min_independent_units, spec.min_independent_units),
        ("rotation_fuel_model", rotation_fuel_model, spec.rotation.fuel_model),
        (
            "rotation_moisture_preset",
            tuple(rotation_moisture_preset) if rotation_moisture_preset is not None else None,
            (spec.rotation.dead_moisture_class, spec.rotation.live_moisture_class),
        ),
        ("rotation_grid_size", rotation_grid_size, spec.rotation.grid_size),
    )
    for label, provided, expected in exact_checks:
        if provided is not None and provided != expected:
            conflicts.append(f"{label} ({provided!r} != {expected!r})")

    float_checks: tuple[tuple[str, float | None, float, float], ...] = (
        ("equivalence_margin", equivalence_margin, spec.equivalence_margin, 1e-12),
        (
            "rotation_midflame_wind_mps",
            rotation_midflame_wind_mps,
            spec.rotation.midflame_wind_mps,
            1e-12,
        ),
        ("rotation_cell_size_m", rotation_cell_size_m, spec.rotation.cell_size_m, 1e-12),
        ("rotation_duration_s", rotation_duration_s, spec.rotation.duration_s, 1e-12),
        ("rotation_phi_atol", rotation_phi_atol, spec.rotation.phi_atol, 1e-15),
        ("rotation_min_iou", rotation_min_iou, spec.rotation.min_rotation_iou, 1e-12),
    )
    for label, provided, expected, tol in float_checks:
        if provided is not None and not math.isclose(provided, expected, rel_tol=0.0, abs_tol=tol):
            conflicts.append(f"{label} ({provided} != {expected})")

    if conflicts:
        raise ValueError(
            f"Explicit E6 physics argument(s) conflict with {source_label}: {', '.join(conflicts)}."
        )


def build_e6_reference_contract(
    references: tuple[GoldenReferenceCase, ...] | None = None,
    *,
    spec: E6PhysicsSpec | None = None,
    comparator_id: str | None = None,
    selection_rationale: str | None = None,
    equivalence_margin: float | None = None,
    n_bootstrap: int | None = None,
    seed: int | None = None,
    min_independent_units: int | None = None,
    rotation_fuel_model: str | None = None,
    rotation_midflame_wind_mps: float | None = None,
    rotation_moisture_preset: tuple[int, int] | None = None,
    rotation_grid_size: int | None = None,
    rotation_cell_size_m: float | None = None,
    rotation_duration_s: float | None = None,
    rotation_phi_atol: float | None = None,
    rotation_min_iou: float | None = None,
    held_out_references: tuple[GoldenReferenceCase, ...] | None = None,
    finney_lb_references: tuple[FinneyLBReferenceCase, ...] | None = None,
    candidate_features: dict[str, Any] | None = None,
) -> EvaluationContract:
    """Freeze the complete E6 reference benchmark specification BEFORE scoring.

    Constructs (or validates) a single typed ``E6PhysicsSpec`` and embeds it directly into
    an immutable ``EvaluationContract`` so mutating ANY scoring input changes
    ``contract.sha256()`` AND the runner executes directly from that same decoded spec.
    """
    if spec is not None:
        _assert_no_e6_spec_conflicts(
            spec,
            source_label="provided E6PhysicsSpec",
            references=references,
            comparator_id=comparator_id,
            selection_rationale=selection_rationale,
            equivalence_margin=equivalence_margin,
            n_bootstrap=n_bootstrap,
            seed=seed,
            min_independent_units=min_independent_units,
            rotation_fuel_model=rotation_fuel_model,
            rotation_midflame_wind_mps=rotation_midflame_wind_mps,
            rotation_moisture_preset=rotation_moisture_preset,
            rotation_grid_size=rotation_grid_size,
            rotation_cell_size_m=rotation_cell_size_m,
            rotation_duration_s=rotation_duration_s,
            rotation_phi_atol=rotation_phi_atol,
            rotation_min_iou=rotation_min_iou,
            held_out_references=held_out_references,
            finney_lb_references=finney_lb_references,
        )
        active_spec = spec
    else:
        preset = (
            ROTATION_MOISTURE_PRESET
            if rotation_moisture_preset is None
            else tuple(rotation_moisture_preset)
        )
        rotation_spec = E6RotationSpec(
            fuel_model="GR2" if rotation_fuel_model is None else rotation_fuel_model,
            midflame_wind_mps=(
                2.2352 if rotation_midflame_wind_mps is None else rotation_midflame_wind_mps
            ),
            dead_moisture_class=preset[0],
            live_moisture_class=preset[1],
            grid_size=51 if rotation_grid_size is None else rotation_grid_size,
            cell_size_m=20.0 if rotation_cell_size_m is None else rotation_cell_size_m,
            duration_s=360.0 if rotation_duration_s is None else rotation_duration_s,
            phi_atol=1e-6 if rotation_phi_atol is None else rotation_phi_atol,
            min_rotation_iou=1.0 if rotation_min_iou is None else rotation_min_iou,
            finney_lb_references=(
                FINNEY_EQ13_LB_REFERENCES
                if finney_lb_references is None
                else tuple(finney_lb_references)
            ),
        )
        active_spec = E6PhysicsSpec(
            references=(
                _active_golden_references() if references is None else tuple(references)
            ),
            held_out_references=(
                BEHAVE_HELD_OUT_DIAGNOSTIC_REFERENCES
                if held_out_references is None
                else tuple(held_out_references)
            ),
            rotation=rotation_spec,
            comparator_id=(
                "pinned_behave_reference_values" if comparator_id is None else comparator_id
            ),
            selection_rationale=(
                E6_REFERENCE_SELECTION_RATIONALE
                if selection_rationale is None
                else selection_rationale
            ),
            equivalence_margin=0.15 if equivalence_margin is None else equivalence_margin,
            n_bootstrap=1000 if n_bootstrap is None else n_bootstrap,
            seed=20261213 if seed is None else seed,
            min_independent_units=(
                5 if min_independent_units is None else min_independent_units
            ),
        )

    return active_spec.to_contract(candidate_features=candidate_features)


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
    dead_moisture_class: int = ROTATION_MOISTURE_PRESET[0]
    live_moisture_class: int = ROTATION_MOISTURE_PRESET[1]
    grid_size: int = 51
    cell_size_m: float = 20.0
    duration_s: float = 360.0
    phi_atol: float = 1e-6
    min_rotation_iou: float = 1.0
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
                "fuel_model": self.fuel_model,
                "midflame_wind_mps": self.midflame_wind_mps,
                "min_mask_iou": self.min_mask_iou,
                "max_phi_abs_diff": self.max_phi_abs_diff,
            },
        )


def check_cardinal_wind_rotation_symmetry(
    *,
    fuel_model: str = "GR2",
    midflame_wind_mps: float = 2.2352,
    dead_moisture_class: int = ROTATION_MOISTURE_PRESET[0],
    live_moisture_class: int = ROTATION_MOISTURE_PRESET[1],
    grid_size: int = 51,
    cell_size_m: float = 20.0,
    duration_s: float = 360.0,
    fault: PhysicsFaultMode = "none",
    phi_atol: float = 1e-6,
    min_rotation_iou: float = 1.0,
) -> WindRotationSymmetryResult:
    """Test 0, 90, 180, and 270 deg wind rotations on a symmetric grid.

    Rotating wind direction clockwise by ``k * 90`` degrees (North -> East -> South -> West)
    must rotate the output grid clockwise by ``k * 90`` degrees. Back-rotating by
    ``np.rot90(arr, k=k)`` (counter-clockwise ``k`` quarter-turns) must recover the 0 deg
    mask with ``IoU >= min_rotation_iou`` (default ``1.0``) and ``max |phi_rot - phi_0| <= phi_atol``.
    """
    ref_out = simulate_symmetric_spread_2d(
        wind_direction_deg=0.0,
        midflame_wind_mps=midflame_wind_mps,
        fuel_model=fuel_model,
        dead_moisture_class=dead_moisture_class,
        live_moisture_class=live_moisture_class,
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
            dead_moisture_class=dead_moisture_class,
            live_moisture_class=live_moisture_class,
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
        passed = (iou >= min_rotation_iou) and (phi_diff <= phi_atol)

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
        dead_moisture_class=dead_moisture_class,
        live_moisture_class=live_moisture_class,
        grid_size=grid_size,
        cell_size_m=cell_size_m,
        duration_s=duration_s,
        phi_atol=phi_atol,
        min_rotation_iou=min_rotation_iou,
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

    physics_spec: E6PhysicsSpec
    reference_contract: EvaluationContract
    reference_contract_sha256: str
    finney_lb_check: FinneyLengthToBreadthCheckResult
    held_out_diagnostics: GoldenPhysicsCheckResult
    clean: PhysicsChallengeArm
    fault_speed_unit_mph: PhysicsChallengeArm
    fault_ns_upwind_stencil: PhysicsChallengeArm
    suite_passed: bool
    caveats: list[str] = Field(default_factory=list)


def _check_golden_cases_match_spec(
    label: str,
    observed: GoldenPhysicsCheckResult,
    expected_refs: tuple[GoldenReferenceCase, ...],
) -> list[str]:
    mismatches: list[str] = []
    if observed.n_cases != len(expected_refs) or len(observed.cases) != len(expected_refs):
        return [f"{label}.n_cases ({observed.n_cases} != {len(expected_refs)})"]
    for obs_case, exp_ref in zip(observed.cases, expected_refs, strict=True):
        if obs_case.case_id != exp_ref.case_id:
            mismatches.append(f"{label}.case_id ({obs_case.case_id!r} != {exp_ref.case_id!r})")
        if obs_case.fuel_model != exp_ref.fuel_model:
            mismatches.append(
                f"{label}[{exp_ref.case_id}].fuel_model ({obs_case.fuel_model!r} != {exp_ref.fuel_model!r})"
            )
        if not math.isclose(obs_case.ros_rel_tol, exp_ref.ros_rel_tol, rel_tol=0.0, abs_tol=1e-12):
            mismatches.append(
                f"{label}[{exp_ref.case_id}].ros_rel_tol ({obs_case.ros_rel_tol} != {exp_ref.ros_rel_tol})"
            )
        if not math.isclose(
            obs_case.flame_length_rel_tol,
            exp_ref.flame_length_rel_tol,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            mismatches.append(
                f"{label}[{exp_ref.case_id}].flame_length_rel_tol ({obs_case.flame_length_rel_tol} != {exp_ref.flame_length_rel_tol})"
            )
        if not math.isclose(
            obs_case.expected_ros_mps, exp_ref.expected_ros_mps, rel_tol=0.0, abs_tol=1e-9
        ):
            mismatches.append(f"{label}[{exp_ref.case_id}].expected_ros_mps")
        if not math.isclose(
            obs_case.expected_flame_length_m,
            exp_ref.expected_flame_length_m,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            mismatches.append(f"{label}[{exp_ref.case_id}].expected_flame_length_m")
    return mismatches


def _check_rotation_matches_spec(
    label: str,
    observed: WindRotationSymmetryResult,
    expected: E6RotationSpec,
) -> list[str]:
    mismatches: list[str] = []
    if observed.fuel_model != expected.fuel_model:
        mismatches.append(f"{label}.fuel_model ({observed.fuel_model!r} != {expected.fuel_model!r})")
    if not math.isclose(
        observed.midflame_wind_mps, expected.midflame_wind_mps, rel_tol=0.0, abs_tol=1e-12
    ):
        mismatches.append(
            f"{label}.midflame_wind_mps ({observed.midflame_wind_mps} != {expected.midflame_wind_mps})"
        )
    if observed.dead_moisture_class != expected.dead_moisture_class:
        mismatches.append(f"{label}.dead_moisture_class")
    if observed.live_moisture_class != expected.live_moisture_class:
        mismatches.append(f"{label}.live_moisture_class")
    if observed.grid_size != expected.grid_size:
        mismatches.append(f"{label}.grid_size ({observed.grid_size} != {expected.grid_size})")
    if not math.isclose(observed.cell_size_m, expected.cell_size_m, rel_tol=0.0, abs_tol=1e-12):
        mismatches.append(f"{label}.cell_size_m")
    if not math.isclose(observed.duration_s, expected.duration_s, rel_tol=0.0, abs_tol=1e-12):
        mismatches.append(f"{label}.duration_s")
    if not math.isclose(observed.phi_atol, expected.phi_atol, rel_tol=0.0, abs_tol=1e-15):
        mismatches.append(f"{label}.phi_atol")
    if not math.isclose(
        observed.min_rotation_iou, expected.min_rotation_iou, rel_tol=0.0, abs_tol=1e-12
    ):
        mismatches.append(f"{label}.min_rotation_iou")
    return mismatches


def _check_finney_lb_matches_spec(
    observed: FinneyLengthToBreadthCheckResult,
    expected_refs: tuple[FinneyLBReferenceCase, ...],
) -> list[str]:
    mismatches: list[str] = []
    if observed.n_cases != len(expected_refs) or len(observed.cases) != len(expected_refs):
        return [f"finney_lb.n_cases ({observed.n_cases} != {len(expected_refs)})"]
    for obs_case, exp_ref in zip(observed.cases, expected_refs, strict=True):
        if obs_case.case_id != exp_ref.case_id:
            mismatches.append(f"finney_lb.case_id ({obs_case.case_id!r} != {exp_ref.case_id!r})")
        if not math.isclose(
            obs_case.midflame_wind_mps, exp_ref.midflame_wind_mps, rel_tol=0.0, abs_tol=1e-12
        ):
            mismatches.append(f"finney_lb[{exp_ref.case_id}].midflame_wind_mps")
        if not math.isclose(obs_case.expected_lb, exp_ref.expected_lb, rel_tol=0.0, abs_tol=1e-12):
            mismatches.append(f"finney_lb[{exp_ref.case_id}].expected_lb")
        if not math.isclose(obs_case.abs_tol, exp_ref.abs_tol, rel_tol=0.0, abs_tol=1e-15):
            mismatches.append(f"finney_lb[{exp_ref.case_id}].abs_tol")
    return mismatches


def verify_e6_suite_matches_contract(
    suite: PhysicsChallengeSuiteResult,
    contract: EvaluationContract,
    *,
    check_contract_digest: bool = True,
) -> E6PhysicsSpec:
    """Fail closed if a PhysicsChallengeSuiteResult's executed settings differ from contract."""
    expected_spec = E6PhysicsSpec.from_contract(contract)
    mismatches: list[str] = []

    if check_contract_digest:
        expected_digest = contract.sha256()
        if suite.reference_contract_sha256 != expected_digest:
            mismatches.append(
                f"reference_contract_sha256 ({suite.reference_contract_sha256} != {expected_digest})"
            )
        if suite.reference_contract.sha256() != expected_digest:
            mismatches.append("reference_contract.sha256()")

    if check_contract_digest:
        if suite.physics_spec.canonical_scoring_dict() != expected_spec.canonical_scoring_dict():
            mismatches.append("physics_spec")
    else:
        if suite.physics_spec.to_truth_payload() != expected_spec.to_truth_payload():
            mismatches.append("physics_spec.truth_payload")

    mismatches.extend(
        _check_finney_lb_matches_spec(
            suite.finney_lb_check, expected_spec.rotation.finney_lb_references
        )
    )
    for arm_label, arm in (
        ("clean", suite.clean),
        ("fault_speed_unit_mph", suite.fault_speed_unit_mph),
        ("fault_ns_upwind_stencil", suite.fault_ns_upwind_stencil),
    ):
        mismatches.extend(
            _check_golden_cases_match_spec(
                f"{arm_label}.golden", arm.golden, expected_spec.references
            )
        )
        mismatches.extend(
            _check_rotation_matches_spec(
                f"{arm_label}.rotation", arm.rotation, expected_spec.rotation
            )
        )
    mismatches.extend(
        _check_golden_cases_match_spec(
            "held_out_diagnostics",
            suite.held_out_diagnostics,
            expected_spec.held_out_references,
        )
    )

    if mismatches:
        raise ValueError(
            "E6 physics suite executed settings do not match reference EvaluationContract: "
            + "; ".join(mismatches)
        )
    return expected_spec


def _resolve_e6_spec_and_contract(
    *,
    spec: E6PhysicsSpec | None,
    contract: EvaluationContract | None,
    references: tuple[GoldenReferenceCase, ...] | None,
    rotation_fuel_model: str | None,
    rotation_midflame_wind_mps: float | None,
    rotation_moisture_preset: tuple[int, int] | None,
    rotation_grid_size: int | None,
    rotation_cell_size_m: float | None,
    rotation_duration_s: float | None,
    rotation_phi_atol: float | None,
    rotation_min_iou: float | None,
    held_out_references: tuple[GoldenReferenceCase, ...] | None,
    finney_lb_references: tuple[FinneyLBReferenceCase, ...] | None,
) -> tuple[E6PhysicsSpec, EvaluationContract]:
    """Resolve one typed E6PhysicsSpec and EvaluationContract, rejecting any conflicting overrides."""
    if contract is not None:
        contract_spec = E6PhysicsSpec.from_contract(contract)
        if spec is not None and spec.canonical_scoring_dict() != contract_spec.canonical_scoring_dict():
            raise ValueError(
                "Explicit 'spec' conflicts with the provided reference EvaluationContract."
            )
        _assert_no_e6_spec_conflicts(
            contract_spec,
            source_label="provided reference EvaluationContract",
            references=references,
            rotation_fuel_model=rotation_fuel_model,
            rotation_midflame_wind_mps=rotation_midflame_wind_mps,
            rotation_moisture_preset=rotation_moisture_preset,
            rotation_grid_size=rotation_grid_size,
            rotation_cell_size_m=rotation_cell_size_m,
            rotation_duration_s=rotation_duration_s,
            rotation_phi_atol=rotation_phi_atol,
            rotation_min_iou=rotation_min_iou,
            held_out_references=held_out_references,
            finney_lb_references=finney_lb_references,
        )
        return contract_spec, contract

    frozen_contract = build_e6_reference_contract(
        references=references,
        spec=spec,
        rotation_fuel_model=rotation_fuel_model,
        rotation_midflame_wind_mps=rotation_midflame_wind_mps,
        rotation_moisture_preset=rotation_moisture_preset,
        rotation_grid_size=rotation_grid_size,
        rotation_cell_size_m=rotation_cell_size_m,
        rotation_duration_s=rotation_duration_s,
        rotation_phi_atol=rotation_phi_atol,
        rotation_min_iou=rotation_min_iou,
        held_out_references=held_out_references,
        finney_lb_references=finney_lb_references,
    )
    return E6PhysicsSpec.from_contract(frozen_contract), frozen_contract


def run_physics_challenge_suite(
    *,
    spec: E6PhysicsSpec | None = None,
    references: tuple[GoldenReferenceCase, ...] | None = None,
    contract: EvaluationContract | None = None,
    rotation_fuel_model: str | None = None,
    rotation_midflame_wind_mps: float | None = None,
    rotation_moisture_preset: tuple[int, int] | None = None,
    rotation_grid_size: int | None = None,
    rotation_cell_size_m: float | None = None,
    rotation_duration_s: float | None = None,
    rotation_phi_atol: float | None = None,
    rotation_min_iou: float | None = None,
    held_out_references: tuple[GoldenReferenceCase, ...] | None = None,
    finney_lb_references: tuple[FinneyLBReferenceCase, ...] | None = None,
) -> PhysicsChallengeSuiteResult:
    """Resolve one typed E6PhysicsSpec from contract (or freeze it first), then run all checks from it."""
    active_spec, frozen_contract = _resolve_e6_spec_and_contract(
        spec=spec,
        contract=contract,
        references=references,
        rotation_fuel_model=rotation_fuel_model,
        rotation_midflame_wind_mps=rotation_midflame_wind_mps,
        rotation_moisture_preset=rotation_moisture_preset,
        rotation_grid_size=rotation_grid_size,
        rotation_cell_size_m=rotation_cell_size_m,
        rotation_duration_s=rotation_duration_s,
        rotation_phi_atol=rotation_phi_atol,
        rotation_min_iou=rotation_min_iou,
        held_out_references=held_out_references,
        finney_lb_references=finney_lb_references,
    )
    rot_spec = active_spec.rotation
    finney_lb = check_finney_length_to_breadth(references=rot_spec.finney_lb_references)

    def _run_arm(arm_name: str, fault: PhysicsFaultMode) -> PhysicsChallengeArm:
        g = check_behave_golden_values(references=active_spec.references, fault=fault)
        r = check_cardinal_wind_rotation_symmetry(
            fuel_model=rot_spec.fuel_model,
            midflame_wind_mps=rot_spec.midflame_wind_mps,
            dead_moisture_class=rot_spec.dead_moisture_class,
            live_moisture_class=rot_spec.live_moisture_class,
            grid_size=rot_spec.grid_size,
            cell_size_m=rot_spec.cell_size_m,
            duration_s=rot_spec.duration_s,
            fault=fault,
            phi_atol=rot_spec.phi_atol,
            min_rotation_iou=rot_spec.min_rotation_iou,
        )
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
    held_out = check_behave_held_out_diagnostics(references=active_spec.held_out_references)

    # Orthogonal detection proof:
    # - independent Finney Eq. 13 m/s L/B check passes
    # - clean passes BOTH golden and rotation
    # - mph speed-unit error passes rotation symmetry YET fails Behave golden values
    # - N-S upwind stencil error passes Behave golden values YET fails rotation symmetry
    suite_passed = bool(
        finney_lb.status == CheckStatus.PASS
        and clean.overall_status == CheckStatus.PASS
        and mph_fault.golden.status == CheckStatus.FAIL
        and mph_fault.rotation.status == CheckStatus.PASS
        and mph_fault.overall_status == CheckStatus.FAIL
        and stencil_fault.golden.status == CheckStatus.PASS
        and stencil_fault.rotation.status == CheckStatus.FAIL
        and stencil_fault.overall_status == CheckStatus.FAIL
    )

    result = PhysicsChallengeSuiteResult(
        physics_spec=active_spec,
        reference_contract=frozen_contract,
        reference_contract_sha256=frozen_contract.sha256(),
        finney_lb_check=finney_lb,
        held_out_diagnostics=held_out,
        clean=clean,
        fault_speed_unit_mph=mph_fault,
        fault_ns_upwind_stencil=stencil_fault,
        suite_passed=suite_passed,
        caveats=[
            "A correct point calculation or symmetric spread kernel cannot establish operational forecast skill.",
            "Golden references cover six selected INT-122 cases (exploratory regression check) from USDA FS Anderson (1982, GTR INT-122) at 5 mi/h midflame wind, 8% dead moisture, 100% live moisture, 0% slope — never self-referenced or rounded pyrothermel outputs.",
            "Per-case tolerances (6-22% ROS, 6-8% flame length) and the 15% aggregate equivalence margin are exploratory regression tolerances frozen in the EvaluationContract before scoring; Anderson (1982) establishes the printed targets, not the acceptance limits.",
            f"Held-out scope diagnostic published transparently: {held_out.summary}",
        ],
    )
    verify_e6_suite_matches_contract(result, frozen_contract)
    return result
