"""Information value analysis: sensor, latency, feedback, and frozen-field controls.

Answers:
- "Would better imagery or lower latency help more than a better model?"
- "Are we limited by model capability, sensor coverage, latency, or feedback quality?"
- "Where does Earth-2 (or another dynamic weather downscaler) provide genuinely
  time-varying information beyond a frozen pre-issue field?"
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.metrics.typed_metrics import paired_cluster_mean_ci

LeverCategory = Literal["model_upgrade", "sensor_addition", "latency_reduction", "feedback_quality"]
SensorValueVerdict = Literal[
    "SENSOR_VALUE_SUPPORTED",
    "PLACEBO_NOT_CLEARED",
    "NO_CLEAR_VALUE",
    "INSUFFICIENT_CLUSTERS",
]
WeatherDynamicVerdict = Literal[
    "DYNAMIC_SKILL_SUPPORTED",
    "FROZEN_FIELD_EXPLAINS_GAIN",
    "NO_GAIN_OVER_CALIBRATED_BASELINE",
    "INSUFFICIENT_STATIONS",
]


class PairedLeverEstimate(BaseModel):
    """Paired cluster-level lift of one candidate intervention (model, sensor, or feedback)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lever_name: str = Field(min_length=1)
    category: LeverCategory
    units: str = Field(min_length=1)
    n_clusters: int = Field(ge=0)
    mean_gain: float
    ci_low: float
    ci_high: float
    actionable_share: float = Field(ge=0.0, le=1.0)
    clears_zero: bool
    clears_margin: bool
    target_margin: float = Field(ge=0.0)


class SensorAblationSummary(BaseModel):
    """Paired value of a sensor against both a no-sensor baseline and a spatial placebo."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sensor_name: str = Field(min_length=1)
    n_clusters: int = Field(ge=0)
    gain_vs_no_sensor: float
    ci_low_vs_no_sensor: float
    ci_high_vs_no_sensor: float
    gain_vs_placebo: float | None = None
    ci_low_vs_placebo: float | None = None
    ci_high_vs_placebo: float | None = None
    covered_subset_gain: float | None = None
    actionable_coverage_share: float = Field(ge=0.0, le=1.0)
    target_margin: float = Field(ge=0.0)
    verdict: SensorValueVerdict
    rationale: str


class BottleneckDiagnosis(BaseModel):
    """Ranks model, sensor, latency, and feedback levers to guide next research spend."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary_bottleneck: LeverCategory | Literal["none_clear"]
    top_lever_name: str | None = None
    ranked_levers: tuple[PairedLeverEstimate, ...]
    recommendation: str


class DynamicWeatherControlResult(BaseModel):
    """Tests whether dynamic downscaling beats BOTH calibrated baseline and a frozen field."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(min_length=1)
    metric_units: str = "m/s"
    n_stations: int = Field(ge=0)
    n_station_hours: int = Field(ge=0)
    calibrated_baseline_rmse: float
    dynamic_model_rmse: float
    frozen_control_rmse: float
    gain_over_baseline: float
    ci_low_over_baseline: float
    ci_high_over_baseline: float
    dynamic_minus_frozen_gain: float
    ci_low_over_frozen: float
    ci_high_over_frozen: float
    verdict: WeatherDynamicVerdict
    rationale: str


def evaluate_lever_gain(
    *,
    lever_name: str,
    category: LeverCategory,
    candidate_by_cluster: Sequence[float],
    baseline_by_cluster: Sequence[float],
    units: str = "precision_pp",
    higher_is_better: bool = True,
    actionable_share: float = 1.0,
    target_margin: float = 0.0,
    n_bootstrap: int = 5_000,
    seed: int = 20261214,
    alpha: float = 0.05,
) -> PairedLeverEstimate:
    """Compute paired cluster gain for one candidate research lever."""
    cand = np.asarray(candidate_by_cluster, dtype=float)
    base = np.asarray(baseline_by_cluster, dtype=float)
    if cand.shape != base.shape or cand.ndim != 1 or len(cand) < 2:
        raise ValueError("candidate_by_cluster and baseline_by_cluster must be 1D with >=2 items.")
    diffs = (cand - base) if higher_is_better else (base - cand)
    ci = paired_cluster_mean_ci(
        diffs, n_bootstrap=n_bootstrap, seed=seed, alpha=alpha, method="percentile"
    )
    mean_v, lo, hi = ci.mean, ci.ci_low, ci.ci_high
    boundary = math.nextafter(target_margin, math.inf) if target_margin else 0.0
    return PairedLeverEstimate(
        lever_name=lever_name,
        category=category,
        units=units,
        n_clusters=len(diffs),
        mean_gain=round(mean_v, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
        actionable_share=round(float(actionable_share), 4),
        clears_zero=bool(lo > 0.0),
        clears_margin=bool(lo > boundary),
        target_margin=float(target_margin),
    )


def evaluate_sensor_ablation(
    *,
    sensor_name: str,
    with_sensor_by_cluster: Sequence[float],
    without_sensor_by_cluster: Sequence[float],
    placebo_by_cluster: Sequence[float] | None = None,
    covered_subset_gain: float | None = None,
    actionable_coverage_share: float = 1.0,
    target_margin: float = 2.0,
    min_clusters: int = 5,
    n_bootstrap: int = 5_000,
    seed: int = 20261214,
) -> SensorAblationSummary:
    """Evaluate marginal value of a sensor against no-sensor and optional shifted placebo."""
    ws = np.asarray(with_sensor_by_cluster, dtype=float)
    wo = np.asarray(without_sensor_by_cluster, dtype=float)
    if ws.shape != wo.shape or ws.ndim != 1:
        raise ValueError("with_sensor_by_cluster and without_sensor_by_cluster must match shape.")
    if len(ws) < min_clusters:
        return SensorAblationSummary(
            sensor_name=sensor_name,
            n_clusters=len(ws),
            gain_vs_no_sensor=float(np.mean(ws - wo)) if len(ws) else 0.0,
            ci_low_vs_no_sensor=0.0,
            ci_high_vs_no_sensor=0.0,
            actionable_coverage_share=actionable_coverage_share,
            target_margin=target_margin,
            verdict="INSUFFICIENT_CLUSTERS",
            rationale=f"Only {len(ws)} clusters (< minimum {min_clusters}).",
        )

    ci_no = paired_cluster_mean_ci(
        ws - wo, n_bootstrap=n_bootstrap, seed=seed, alpha=0.05, method="percentile"
    )
    m_no, lo_no, hi_no = ci_no.mean, ci_no.ci_low, ci_no.ci_high
    m_pl = lo_pl = hi_pl = None
    if placebo_by_cluster is not None:
        pl = np.asarray(placebo_by_cluster, dtype=float)
        if pl.shape != ws.shape:
            raise ValueError("placebo_by_cluster must match cluster length.")
        ci_pl = paired_cluster_mean_ci(
            ws - pl, n_bootstrap=n_bootstrap, seed=seed, alpha=0.05, method="percentile"
        )
        m_pl, lo_pl, hi_pl = ci_pl.mean, ci_pl.ci_low, ci_pl.ci_high

    boundary = math.nextafter(target_margin, math.inf) if target_margin else 0.0
    clears_no = lo_no > boundary
    clears_pl = True if lo_pl is None else (lo_pl > boundary)

    if clears_no and clears_pl:
        verdict: SensorValueVerdict = "SENSOR_VALUE_SUPPORTED"
        rationale = (
            f"{sensor_name} clears +{target_margin:.2f} margin vs no-sensor "
            f"({m_no:+.2f} [{lo_no:+.2f}, {hi_no:+.2f}]) and placebo."
        )
    elif clears_no and not clears_pl:
        verdict = "PLACEBO_NOT_CLEARED"
        rationale = (
            f"{sensor_name} beats no-sensor ({m_no:+.2f}) but fails to clear spatial/timing "
            f"placebo ({m_pl:+.2f} [{lo_pl:+.2f}, {hi_pl:+.2f}]); spatial confounding likely."
        )
    else:
        verdict = "NO_CLEAR_VALUE"
        rationale = (
            f"{sensor_name} lower bound ({lo_no:+.2f}) does not clear +{target_margin:.2f} "
            f"margin (usable coverage share={actionable_coverage_share:.1%})."
        )

    return SensorAblationSummary(
        sensor_name=sensor_name,
        n_clusters=len(ws),
        gain_vs_no_sensor=round(m_no, 4),
        ci_low_vs_no_sensor=round(lo_no, 4),
        ci_high_vs_no_sensor=round(hi_no, 4),
        gain_vs_placebo=None if m_pl is None else round(m_pl, 4),
        ci_low_vs_placebo=None if lo_pl is None else round(lo_pl, 4),
        ci_high_vs_placebo=None if hi_pl is None else round(hi_pl, 4),
        covered_subset_gain=None if covered_subset_gain is None else round(covered_subset_gain, 4),
        actionable_coverage_share=round(float(actionable_coverage_share), 4),
        target_margin=float(target_margin),
        verdict=verdict,
        rationale=rationale,
    )


def diagnose_primary_bottleneck(
    levers: Sequence[PairedLeverEstimate],
) -> BottleneckDiagnosis:
    """Rank model, sensor, latency, and feedback levers by verified lower bound then mean."""
    if not levers:
        raise ValueError("levers must contain at least one PairedLeverEstimate.")
    ranked = tuple(
        sorted(
            levers,
            key=lambda item: (item.clears_margin, item.clears_zero, item.ci_low, item.mean_gain),
            reverse=True,
        )
    )
    top = ranked[0]
    if not top.clears_zero:
        return BottleneckDiagnosis(
            primary_bottleneck="none_clear",
            top_lever_name=None,
            ranked_levers=ranked,
            recommendation=(
                "No candidate lever clears zero; prioritize data/coverage inspection "
                "or a sharper within-fire hypothesis before further model training."
            ),
        )
    return BottleneckDiagnosis(
        primary_bottleneck=top.category,
        top_lever_name=top.lever_name,
        ranked_levers=ranked,
        recommendation=(
            f"Prioritize {top.category} ({top.lever_name}: {top.mean_gain:+.3f} "
            f"[{top.ci_low:+.3f}, {top.ci_high:+.3f}] {top.units}, "
            f"actionable_share={top.actionable_share:.1%}) over lower-ranked levers."
        ),
    )


def evaluate_dynamic_vs_frozen_weather_control(
    station_rows: pd.DataFrame,
    *,
    model_name: str,
    station_col: str = "station_id",
    baseline_err_col: str = "calibrated_baseline_err",
    dynamic_err_col: str = "dynamic_model_err",
    frozen_err_col: str = "frozen_preissue_err",
    min_stations: int = 5,
    n_bootstrap: int = 5_000,
    seed: int = 20261214,
) -> DynamicWeatherControlResult:
    """Test whether dynamic weather downscaling beats calibrated baseline AND a frozen field."""
    required = {station_col, baseline_err_col, dynamic_err_col, frozen_err_col}
    missing = sorted(required - set(station_rows.columns))
    if missing:
        raise ValueError(f"Missing required station-hour columns: {missing}")

    per_station = []
    for _, grp in station_rows.groupby(station_col, sort=True):
        b_rmse = float(np.sqrt(np.mean(grp[baseline_err_col].to_numpy(dtype=float) ** 2)))
        d_rmse = float(np.sqrt(np.mean(grp[dynamic_err_col].to_numpy(dtype=float) ** 2)))
        f_rmse = float(np.sqrt(np.mean(grp[frozen_err_col].to_numpy(dtype=float) ** 2)))
        per_station.append((b_rmse, d_rmse, f_rmse))

    arr = np.asarray(per_station, dtype=float)
    n_st = len(arr)
    if n_st < min_stations:
        b_m = float(arr[:, 0].mean()) if n_st else 0.0
        d_m = float(arr[:, 1].mean()) if n_st else 0.0
        f_m = float(arr[:, 2].mean()) if n_st else 0.0
        return DynamicWeatherControlResult(
            model_name=model_name,
            n_stations=n_st,
            n_station_hours=len(station_rows),
            calibrated_baseline_rmse=round(b_m, 4),
            dynamic_model_rmse=round(d_m, 4),
            frozen_control_rmse=round(f_m, 4),
            gain_over_baseline=round(b_m - d_m, 4),
            ci_low_over_baseline=0.0,
            ci_high_over_baseline=0.0,
            dynamic_minus_frozen_gain=round(f_m - d_m, 4),
            ci_low_over_frozen=0.0,
            ci_high_over_frozen=0.0,
            verdict="INSUFFICIENT_STATIONS",
            rationale=f"Only {n_st} unseen stations (< minimum {min_stations}).",
        )

    ci_gb = paired_cluster_mean_ci(
        arr[:, 0] - arr[:, 1], n_bootstrap=n_bootstrap, seed=seed, alpha=0.05, method="percentile"
    )
    gb_m, gb_lo, gb_hi = ci_gb.mean, ci_gb.ci_low, ci_gb.ci_high
    ci_gf = paired_cluster_mean_ci(
        arr[:, 2] - arr[:, 1], n_bootstrap=n_bootstrap, seed=seed, alpha=0.05, method="percentile"
    )
    gf_m, gf_lo, gf_hi = ci_gf.mean, ci_gf.ci_low, ci_gf.ci_high

    if gb_lo <= 0.0:
        verdict: WeatherDynamicVerdict = "NO_GAIN_OVER_CALIBRATED_BASELINE"
        rationale = (
            f"{model_name} does not beat calibrated baseline across stations "
            f"(gain {gb_m:+.4f} [{gb_lo:+.4f}, {gb_hi:+.4f}] m/s)."
        )
    elif gf_lo <= 0.0:
        verdict = "FROZEN_FIELD_EXPLAINS_GAIN"
        rationale = (
            f"{model_name} beats baseline ({gb_m:+.4f} m/s) but does NOT beat a frozen "
            f"pre-issue field ({gf_m:+.4f} [{gf_lo:+.4f}, {gf_hi:+.4f}] m/s); "
            "time-varying forecast detail remains unproven."
        )
    else:
        verdict = "DYNAMIC_SKILL_SUPPORTED"
        rationale = (
            f"{model_name} beats calibrated baseline ({gb_m:+.4f} m/s) AND frozen "
            f"pre-issue field ({gf_m:+.4f} [{gf_lo:+.4f}, {gf_hi:+.4f}] m/s)."
        )

    return DynamicWeatherControlResult(
        model_name=model_name,
        n_stations=n_st,
        n_station_hours=len(station_rows),
        calibrated_baseline_rmse=round(float(arr[:, 0].mean()), 4),
        dynamic_model_rmse=round(float(arr[:, 1].mean()), 4),
        frozen_control_rmse=round(float(arr[:, 2].mean()), 4),
        gain_over_baseline=round(gb_m, 4),
        ci_low_over_baseline=round(gb_lo, 4),
        ci_high_over_baseline=round(gb_hi, 4),
        dynamic_minus_frozen_gain=round(gf_m, 4),
        ci_low_over_frozen=round(gf_lo, 4),
        ci_high_over_frozen=round(gf_hi, 4),
        verdict=verdict,
        rationale=rationale,
    )
