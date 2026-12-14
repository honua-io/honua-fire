"""Fire regime characterization and out-of-distribution (OOD) shift detection.

Answers: "Is this fire fundamentally different from our training population?"
Explicitly preserves an ``unknown`` class for unmapped vegetation/landscape
tags (preventing silent miscategorization of unmapped EPA/ecoregion sites) and
quantifies distribution shift across terrain, settlement density, vegetation,
climate/moisture, and observation quality.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

LandscapeClass = Literal["urban", "forest", "grass_shrub", "mixed_wui", "other", "unknown"]
RegimeShiftVerdict = Literal[
    "IN_DISTRIBUTION",
    "MODERATE_SHIFT",
    "OUT_OF_DISTRIBUTION",
    "UNCHARACTERIZED_MISSING_METADATA",
]

DEFAULT_NUMERIC_DIMS: tuple[str, ...] = (
    "building_density_per_km2",
    "median_edge_gap_m",
    "canopy_cover_pct",
    "mean_slope_deg",
    "vpd_kpa",
    "optical_usable_share",
    "thermal_viirs_share",
)


class FireRegimeProfile(BaseModel):
    """Structured environmental, settlement, and observation-quality profile of one fire."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    incident_id: str = Field(min_length=1)
    n_buildings: int = Field(ge=0)
    landscape_class: LandscapeClass = "unknown"
    landscape_shares: dict[str, float] = Field(default_factory=dict)
    unknown_landscape_share: float = Field(default=0.0, ge=0.0, le=1.0)
    building_density_per_km2: float | None = None
    median_edge_gap_m: float | None = None
    canopy_cover_pct: float | None = None
    mean_slope_deg: float | None = None
    vpd_kpa: float | None = None
    optical_usable_share: float | None = Field(default=None, ge=0.0, le=1.0)
    thermal_viirs_share: float | None = Field(default=None, ge=0.0, le=1.0)
    missing_frp_share: float | None = Field(default=None, ge=0.0, le=1.0)
    missing_dimensions: tuple[str, ...] = ()


class DimensionShift(BaseModel):
    """Standardized distance between a target fire and training population on one axis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dimension: str
    target_value: float
    train_median: float
    train_scale: float
    robust_z: float
    outside_train_range: bool


class RegimeShiftReport(BaseModel):
    """Out-of-distribution diagnostic comparing a target fire against a training cohort."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_incident_id: str
    n_train_incidents: int = Field(ge=1)
    verdict: RegimeShiftVerdict
    max_abs_robust_z: float | None = None
    rms_robust_z: float | None = None
    unseen_landscape_class: bool = False
    unknown_landscape_share: float = Field(default=0.0, ge=0.0, le=1.0)
    dimensions_checked: int = Field(ge=0)
    dimensions_missing: tuple[str, ...] = ()
    dimension_shifts: tuple[DimensionShift, ...] = ()
    rationale: str


def _normalize_landscape_tag(raw: object) -> LandscapeClass:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "unknown"
    text = str(raw).strip().lower()
    if not text or text in {"nan", "none", "null", "unmapped", "unknown", "na"}:
        return "unknown"
    if "urban" in text or "suburban" in text:
        return "urban"
    if "forest" in text or "timber" in text:
        return "forest"
    if "grass" in text or "shrub" in text or "chaparral" in text:
        return "grass_shrub"
    if "wui" in text or "mixed" in text:
        return "mixed_wui"
    return "other"


def _safe_median(df: pd.DataFrame, col: str) -> float | None:
    if col not in df.columns:
        return None
    vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
    return float(np.median(vals)) if len(vals) > 0 else None


def _safe_mean(df: pd.DataFrame, col: str) -> float | None:
    if col not in df.columns:
        return None
    vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
    return float(np.mean(vals)) if len(vals) > 0 else None


def _safe_bool_share(df: pd.DataFrame, col: str) -> float | None:
    if col not in df.columns or len(df) == 0:
        return None
    series = df[col].dropna()
    if len(series) == 0:
        return None
    return float(np.mean(series.astype(bool).to_numpy()))


def _dominant_landscape(tags: Sequence[LandscapeClass]) -> tuple[LandscapeClass, dict[str, float]]:
    if not tags:
        return "unknown", {"unknown": 1.0}
    counts: dict[str, int] = {}
    for tag in tags:
        counts[tag] = counts.get(tag, 0) + 1
    total = float(len(tags))
    shares = {k: round(v / total, 4) for k, v in sorted(counts.items())}
    known = {k: v for k, v in counts.items() if k != "unknown"}
    if not known:
        return "unknown", shares
    top_known = max(known.items(), key=lambda item: (item[1], item[0]))
    if top_known[1] / total < 0.45 and len(known) >= 2:
        return "mixed_wui", shares
    return top_known[0], shares  # type: ignore[return-value]


def characterize_fire_regime(
    rows: pd.DataFrame,
    *,
    incident_id: str,
    landscape_col: str = "landscape_class",
) -> FireRegimeProfile:
    """Summarize settlement, vegetation, terrain, climate, and sensor quality for one fire."""
    if landscape_col in rows.columns:
        tags = [_normalize_landscape_tag(v) for v in rows[landscape_col].tolist()]
    else:
        tags = ["unknown"] * len(rows)
    dom_class, shares = _dominant_landscape(tags)
    unknown_share = float(shares.get("unknown", 0.0))

    metrics: dict[str, float | None] = {
        "building_density_per_km2": _safe_median(rows, "building_density_per_km2"),
        "median_edge_gap_m": _safe_median(rows, "edge_gap_m"),
        "canopy_cover_pct": _safe_mean(rows, "canopy_cover_pct"),
        "mean_slope_deg": _safe_mean(rows, "slope_deg"),
        "vpd_kpa": _safe_mean(rows, "vpd_kpa"),
        "optical_usable_share": _safe_bool_share(rows, "has_usable_optical"),
        "thermal_viirs_share": _safe_bool_share(rows, "has_viirs_thermal"),
        "missing_frp_share": _safe_bool_share(rows, "missing_frp"),
    }
    missing_dims = tuple(dim for dim in DEFAULT_NUMERIC_DIMS if metrics[dim] is None)
    return FireRegimeProfile(
        incident_id=incident_id,
        n_buildings=len(rows),
        landscape_class=dom_class,
        landscape_shares=shares,
        unknown_landscape_share=unknown_share,
        missing_dimensions=missing_dims,
        **metrics,
    )


def characterize_cohort_regimes(
    rows: pd.DataFrame,
    *,
    incident_col: str = "incident_id",
    landscape_col: str = "landscape_class",
) -> list[FireRegimeProfile]:
    """Build deterministic FireRegimeProfile records for every incident in a cohort."""
    if incident_col not in rows.columns:
        raise ValueError(f"Missing incident column {incident_col!r}.")
    return [
        characterize_fire_regime(grp, incident_id=str(inc), landscape_col=landscape_col)
        for inc, grp in rows.groupby(incident_col, sort=True)
    ]


def _robust_scale(values: np.ndarray) -> float:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if mad > 1e-9:
        return 1.4826 * mad
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return std if std > 1e-9 else 1.0


def _collect_dimension_shifts(
    target: FireRegimeProfile,
    train_profiles: Sequence[FireRegimeProfile],
    dimensions: Sequence[str],
) -> tuple[list[DimensionShift], list[str]]:
    shifts: list[DimensionShift] = []
    missing: list[str] = []
    for dim in dimensions:
        t_val = getattr(target, dim, None)
        tr_vals = [
            float(v)
            for prof in train_profiles
            if (v := getattr(prof, dim, None)) is not None and math.isfinite(float(v))
        ]
        if t_val is None or len(tr_vals) < 3:
            missing.append(dim)
            continue
        arr = np.asarray(tr_vals, dtype=float)
        med = float(np.median(arr))
        scale = _robust_scale(arr)
        rz = float((float(t_val) - med) / scale)
        shifts.append(
            DimensionShift(
                dimension=dim,
                target_value=round(float(t_val), 6),
                train_median=round(med, 6),
                train_scale=round(scale, 6),
                robust_z=round(rz, 4),
                outside_train_range=bool(float(t_val) < float(arr.min()) or float(t_val) > float(arr.max())),
            )
        )
    return shifts, missing


def assess_regime_shift(
    target: FireRegimeProfile,
    train_profiles: Sequence[FireRegimeProfile],
    *,
    dimensions: Sequence[str] = DEFAULT_NUMERIC_DIMS,
    moderate_z_threshold: float = 2.0,
    ood_z_threshold: float = 3.5,
) -> RegimeShiftReport:
    """Assess whether a target fire sits outside the training population's regime."""
    if not train_profiles:
        raise ValueError("train_profiles must contain at least one training incident profile.")
    shifts, missing = _collect_dimension_shifts(target, train_profiles, dimensions)
    train_classes = {p.landscape_class for p in train_profiles if p.landscape_class != "unknown"}
    unseen_class = target.landscape_class != "unknown" and target.landscape_class not in train_classes

    if not shifts:
        return RegimeShiftReport(
            target_incident_id=target.incident_id,
            n_train_incidents=len(train_profiles),
            verdict="UNCHARACTERIZED_MISSING_METADATA",
            unseen_landscape_class=unseen_class,
            unknown_landscape_share=target.unknown_landscape_share,
            dimensions_checked=0,
            dimensions_missing=tuple(missing),
            rationale="Insufficient non-missing regime features to evaluate distribution shift.",
        )

    abs_z = [abs(s.robust_z) for s in shifts]
    max_z = float(max(abs_z))
    rms_z = float(math.sqrt(sum(z * z for z in abs_z) / len(abs_z)))

    if max_z >= ood_z_threshold or (unseen_class and max_z >= moderate_z_threshold):
        verdict: RegimeShiftVerdict = "OUT_OF_DISTRIBUTION"
        rationale = (
            f"Target {target.incident_id!r} exceeds OOD shift threshold "
            f"(max |z|={max_z:.2f}, unseen_landscape={unseen_class}); treat transfer as high risk."
        )
    elif max_z >= moderate_z_threshold or unseen_class or target.unknown_landscape_share > 0.25:
        verdict = "MODERATE_SHIFT"
        rationale = (
            f"Target {target.incident_id!r} shows moderate regime shift "
            f"(max |z|={max_z:.2f}, unseen_landscape={unseen_class}, "
            f"unknown_landscape={target.unknown_landscape_share:.1%})."
        )
    else:
        verdict = "IN_DISTRIBUTION"
        rationale = (
            f"Target {target.incident_id!r} falls within the training cohort regime "
            f"(max |z|={max_z:.2f}, rms |z|={rms_z:.2f})."
        )

    return RegimeShiftReport(
        target_incident_id=target.incident_id,
        n_train_incidents=len(train_profiles),
        verdict=verdict,
        max_abs_robust_z=round(max_z, 4),
        rms_robust_z=round(rms_z, 4),
        unseen_landscape_class=unseen_class,
        unknown_landscape_share=target.unknown_landscape_share,
        dimensions_checked=len(shifts),
        dimensions_missing=tuple(missing),
        dimension_shifts=tuple(shifts),
        rationale=rationale,
    )


def summarize_regime_distribution(
    profiles: Sequence[FireRegimeProfile],
) -> Mapping[str, object]:
    """Summarize landscape class counts and observation-quality quartiles across a cohort."""
    counts: dict[str, int] = {}
    for prof in profiles:
        counts[prof.landscape_class] = counts.get(prof.landscape_class, 0) + 1
    opt = [p.optical_usable_share for p in profiles if p.optical_usable_share is not None]
    viirs = [p.thermal_viirs_share for p in profiles if p.thermal_viirs_share is not None]
    return {
        "n_incidents": len(profiles),
        "landscape_counts": dict(sorted(counts.items())),
        "median_optical_usable_share": round(float(np.median(opt)), 4) if opt else None,
        "median_thermal_viirs_share": round(float(np.median(viirs)), 4) if viirs else None,
        "incidents_with_high_unknown_landscape": sum(
            1 for p in profiles if p.unknown_landscape_share > 0.25
        ),
    }
