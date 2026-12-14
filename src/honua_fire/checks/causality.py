"""Temporal availability, per-fold chronology, spatial buffers, and geospatial metadata checks.

Implements Plan v4 Section 4 (Contract and clock; G1 Inputs; G3 Availability):
- Source clock and availability mode checks (``archive_verified``,
  ``modelled_latency``, ``unknown``): observations must be valid by cutoff;
  forecasts may be valid after cutoff ONLY if issue and availability precede
  cutoff; flags delayed publication, revised observations, and hindsight
  scene selection.
- Per-fold chronological split verification (``max(fold.train_year) < min(fold.test_year)``
  per fold, supporting rolling-origin CV), incident/complex separation,
  spatial station buffer checks (e.g., 25 km), and ``min_prior_incidents``
  warnings (flagging single-incident folds such as Camp 2018 alone).
- Geospatial metadata guards: Sentinel-2 BOA offset resolution using
  ``_resolve_boa_offset_applied_flag`` (never double-subtracting when
  ``earthsearch:boa_offset_applied=True``), LANDFIRE decimeter ``CH / 10``
  scaling verification, ``GDAL_NETCDF_BOTTOMUP="NO"`` and coordinate-axis
  monotonicity checks, and LCC grid-to-earth wind rotation verification.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import (
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
)

S2_PB04_BASELINE: float = 4.0
S2_BOA_OFFSET_DN: float = 1000.0
S2_BOA_OFFSET_REFLECTANCE: float = 0.1
_PB_FILENAME_RE = re.compile(r"_N(\d{2})(\d{2})_")

DEFAULT_HRRR_LON_0: float = -97.5
DEFAULT_HRRR_LAT_1: float = 38.5
DEFAULT_HRRR_LAT_2: float = 38.5
_EARTH_RADIUS_KM: float = 6371.0088


def _parse_utc(value: datetime | str, *, label: str) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise ValueError(f"{label} must be a datetime or ISO-8601 string, got {type(value).__name__}.")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{label} ({dt.isoformat()}) must be timezone-aware (UTC required).")
    return dt.astimezone(UTC)


# ---------------------------------------------------------------------------
# 1. Source Clock & Availability Mode Checks (G3 Availability)
# ---------------------------------------------------------------------------


class SourceClockRecord(BaseModel):
    """Timing and provenance record for an observation or forecast data source."""

    model_config = ConfigDict(frozen=True)

    source_name: str = Field(min_length=1)
    is_forecast: bool = False
    valid_time: datetime
    issue_time: datetime | None = None
    publication_time: datetime | None = None
    revision_time: datetime | None = None
    is_revised: bool = False
    hindsight_selected: bool = False
    scene_selection_window_end: datetime | None = None
    preprocessing_delay_minutes: float = Field(default=0.0, ge=0.0)
    declared_latency_minutes: float | None = Field(default=None, ge=0.0)
    availability_mode: AvailabilityMode = AvailabilityMode.ARCHIVE_VERIFIED
    retrieval_evidence: str = ""
    evidence_type: str = "unspecified"


class ClockCheckResult(BaseModel):
    """Structured outcome of checking a SourceClockRecord against a prediction cutoff."""

    model_config = ConfigDict(frozen=True)

    source_name: str
    is_forecast: bool
    availability_mode: AvailabilityMode
    cutoff_time_utc: str
    valid_time_utc: str
    issue_time_utc: str | None = None
    effective_ready_time_utc: str | None = None
    operational_claim_allowed: bool
    passed: bool
    status: CheckStatus
    violations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def to_check_result(self) -> CheckResult:
        """Convert to a standard CheckResult for ApplicabilityMatrix evaluation."""
        reason = (
            "; ".join(self.violations)
            if self.violations
            else ("; ".join(self.warnings) if self.warnings else "Source clock compliant with cutoff.")
        )
        return CheckResult(
            check_id=f"g3_clock_{self.source_name}",
            family=CheckFamily.G3_AVAILABILITY,
            status=self.status,
            severity=CheckSeverity.REQUIRED,
            reason=reason,
            details=self.model_dump(mode="json"),
        )


def check_source_clock(
    record: SourceClockRecord,
    cutoff_time: datetime | str,
    *,
    require_operational: bool = False,
    extra_delivery_delay_minutes: float = 0.0,
) -> ClockCheckResult:
    """Validate observation/forecast timing and availability mode against a UTC cutoff.

    Plan v4 Section 4 rules:
    - All timestamps are evaluated in UTC.
    - Observations must be valid by cutoff (``valid_time <= cutoff``).
    - Forecasts may be valid after cutoff ONLY if ``issue_time`` and effective
      availability (including preprocessing and declared delivery delays) precede cutoff.
    - Flags delayed publication, revised observations (``is_revised`` or
      ``revision_time > cutoff``), and hindsight scene selection.
    - ``archive_verified`` supports operational availability claims only when
      retrieval/archive evidence is recorded.
    - ``modelled_latency`` applies declared latency assumptions, supports slower
      delivery sensitivity tests, and prohibits claims of observed operational availability.
    - ``unknown`` permits explicitly retrospective description only and blocks
      operational comparisons.
    """
    if extra_delivery_delay_minutes < 0.0 or not math.isfinite(extra_delivery_delay_minutes):
        raise ValueError(f"extra_delivery_delay_minutes must be finite and >= 0, got {extra_delivery_delay_minutes}.")

    cut_utc = _parse_utc(cutoff_time, label="cutoff_time")
    valid_utc = _parse_utc(record.valid_time, label=f"{record.source_name}.valid_time")
    issue_utc = (
        _parse_utc(record.issue_time, label=f"{record.source_name}.issue_time")
        if record.issue_time is not None
        else None
    )
    pub_utc = (
        _parse_utc(record.publication_time, label=f"{record.source_name}.publication_time")
        if record.publication_time is not None
        else None
    )
    rev_utc = (
        _parse_utc(record.revision_time, label=f"{record.source_name}.revision_time")
        if record.revision_time is not None
        else None
    )
    sel_end_utc = (
        _parse_utc(record.scene_selection_window_end, label=f"{record.source_name}.scene_selection_window_end")
        if record.scene_selection_window_end is not None
        else None
    )

    violations: list[str] = []
    warnings: list[str] = []

    # Availability mode semantics
    if record.availability_mode == AvailabilityMode.UNKNOWN:
        if require_operational:
            violations.append("unknown_availability_blocks_operational_claim")
        else:
            warnings.append("unknown_availability_mode_retrospective_only")
    elif record.availability_mode == AvailabilityMode.MODELLED_LATENCY:
        warnings.append("modelled_latency_prohibits_observed_operational_availability_claim")
        if record.declared_latency_minutes is None:
            violations.append("modelled_latency_missing_declared_latency_minutes")
    elif record.availability_mode == AvailabilityMode.ARCHIVE_VERIFIED:
        if require_operational and not record.retrieval_evidence.strip():
            violations.append("archive_verified_missing_retrieval_evidence")

    # Observation vs forecast validity/issue rules
    if record.is_forecast:
        if issue_utc is None:
            violations.append("forecast_missing_issue_time")
        else:
            if issue_utc > cut_utc:
                violations.append(
                    f"forecast_issued_after_cutoff:{issue_utc.isoformat()}>{cut_utc.isoformat()}"
                )
            if valid_utc < issue_utc:
                violations.append(
                    f"forecast_valid_before_issue:{valid_utc.isoformat()}<{issue_utc.isoformat()}"
                )
    else:
        if valid_utc > cut_utc:
            violations.append(
                f"observation_valid_after_cutoff:{valid_utc.isoformat()}>{cut_utc.isoformat()}"
            )

    # Effective feature readiness time (publication, modelled latency, preprocessing, extra delay)
    prep_td = timedelta(minutes=float(record.preprocessing_delay_minutes))
    extra_td = timedelta(minutes=float(extra_delivery_delay_minutes))
    base_ready: datetime | None = None
    if pub_utc is not None:
        base_ready = pub_utc
    elif record.availability_mode == AvailabilityMode.MODELLED_LATENCY and record.declared_latency_minutes is not None:
        anchor = issue_utc if record.is_forecast else valid_utc
        if anchor is not None:
            base_ready = anchor + timedelta(minutes=float(record.declared_latency_minutes))
    elif record.is_forecast and issue_utc is not None:
        base_ready = issue_utc
    elif not record.is_forecast:
        base_ready = valid_utc

    effective_ready = (base_ready + prep_td + extra_td) if base_ready is not None else None
    if pub_utc is not None and pub_utc > cut_utc:
        violations.append(
            f"delayed_publication_after_cutoff:{pub_utc.isoformat()}>{cut_utc.isoformat()}"
        )
    elif effective_ready is not None and effective_ready > cut_utc:
        violations.append(
            f"feature_ready_after_cutoff:{effective_ready.isoformat()}>{cut_utc.isoformat()}"
        )

    # Revised observations & hindsight scene selection
    if record.is_revised:
        if rev_utc is None or rev_utc > cut_utc:
            violations.append("revised_observation_after_cutoff")
    elif rev_utc is not None and rev_utc > cut_utc:
        violations.append(
            f"revised_observation_after_cutoff:{rev_utc.isoformat()}>{cut_utc.isoformat()}"
        )

    if record.hindsight_selected:
        violations.append("hindsight_scene_selection_prohibited")
    if sel_end_utc is not None and sel_end_utc > cut_utc:
        violations.append(
            f"scene_selection_window_exceeds_cutoff:{sel_end_utc.isoformat()}>{cut_utc.isoformat()}"
        )

    passed = len(violations) == 0
    operational_allowed = (
        passed and record.availability_mode == AvailabilityMode.ARCHIVE_VERIFIED
    )
    return ClockCheckResult(
        source_name=record.source_name,
        is_forecast=record.is_forecast,
        availability_mode=record.availability_mode,
        cutoff_time_utc=cut_utc.isoformat(),
        valid_time_utc=valid_utc.isoformat(),
        issue_time_utc=issue_utc.isoformat() if issue_utc else None,
        effective_ready_time_utc=effective_ready.isoformat() if effective_ready else None,
        operational_claim_allowed=operational_allowed,
        passed=passed,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        violations=violations,
        warnings=warnings,
    )


def check_modelled_latency_sensitivity(
    record: SourceClockRecord,
    cutoff_time: datetime | str,
    *,
    extra_delays_minutes: Sequence[float] = (0.0, 30.0, 60.0, 180.0),
) -> dict[str, ClockCheckResult]:
    """Evaluate sensitivity of a ``modelled_latency`` source to slower delivery."""
    return {
        f"+{int(d)}m": check_source_clock(
            record,
            cutoff_time,
            require_operational=False,
            extra_delivery_delay_minutes=float(d),
        )
        for d in extra_delays_minutes
    }


# ---------------------------------------------------------------------------
# 2. Per-Fold Chronology, Incident Separation & Spatial Buffer Checks (G3/G4)
# ---------------------------------------------------------------------------


class FoldSpecification(BaseModel):
    """Per-fold train/test year, incident, and complex membership for rolling-origin CV."""

    model_config = ConfigDict(frozen=True)

    fold_id: str = Field(min_length=1)
    train_years: tuple[int, ...]
    test_years: tuple[int, ...]
    train_incidents: tuple[str, ...] = ()
    test_incidents: tuple[str, ...] = ()
    train_complexes: tuple[str, ...] = ()
    test_complexes: tuple[str, ...] = ()


class FoldChronologyAudit(BaseModel):
    """Audit result for per-fold chronology, incident/complex separation, and prior incident count."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    status: CheckStatus
    n_folds: int
    min_prior_incidents: int
    chronology_violations: list[str] = Field(default_factory=list)
    incident_overlap_violations: list[str] = Field(default_factory=list)
    complex_overlap_violations: list[str] = Field(default_factory=list)
    low_prior_incident_warnings: list[str] = Field(default_factory=list)
    per_fold: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def to_check_results(self) -> list[CheckResult]:
        """Emit a required G3 chronology CheckResult plus an advisory min_prior_incidents warning if triggered."""
        all_violations = (
            self.chronology_violations
            + self.incident_overlap_violations
            + self.complex_overlap_violations
        )
        results = [
            CheckResult(
                check_id="g3_per_fold_chronology_and_separation",
                family=CheckFamily.G3_AVAILABILITY,
                status=self.status,
                severity=CheckSeverity.REQUIRED,
                reason="; ".join(all_violations)
                if all_violations
                else f"All {self.n_folds} folds satisfy max(train_year) < min(test_year) and incident separation.",
                details={
                    "n_folds": self.n_folds,
                    "chronology_violations": self.chronology_violations,
                    "incident_overlap_violations": self.incident_overlap_violations,
                    "complex_overlap_violations": self.complex_overlap_violations,
                },
            )
        ]
        if self.low_prior_incident_warnings:
            results.append(
                CheckResult(
                    check_id="g3_min_prior_incidents_warning",
                    family=CheckFamily.G3_AVAILABILITY,
                    status=CheckStatus.FAIL,
                    severity=CheckSeverity.WARNING,
                    reason="; ".join(self.low_prior_incident_warnings),
                    details={
                        "min_prior_incidents": self.min_prior_incidents,
                        "warnings": self.low_prior_incident_warnings,
                    },
                )
            )
        return results


def check_per_fold_chronology_and_separation(
    folds: Sequence[FoldSpecification],
    *,
    min_prior_incidents: int = 2,
) -> FoldChronologyAudit:
    """Verify ``max(fold.train_year) < min(fold.test_year)`` per fold and incident/complex disjointness.

    Checking per fold (rather than globally across all folds) properly supports
    rolling-origin cross-validation while rejecting any same-year or future-year
    training leakage. Also emits advisory warnings when a fold has fewer than
    ``min_prior_incidents`` distinct training incidents (e.g., Camp-2018-only folds).
    """
    if not folds:
        raise ValueError("folds must be non-empty.")

    chron_violations: list[str] = []
    inc_violations: list[str] = []
    cpx_violations: list[str] = []
    low_prior_warnings: list[str] = []
    per_fold: dict[str, dict[str, Any]] = {}

    for fold in folds:
        if not fold.train_years:
            chron_violations.append(f"{fold.fold_id}:empty_train_years")
            max_tr: int | None = None
        else:
            max_tr = max(fold.train_years)

        if not fold.test_years:
            chron_violations.append(f"{fold.fold_id}:empty_test_years")
            min_te: int | None = None
        else:
            min_te = min(fold.test_years)

        fold_chron_ok = True
        if max_tr is not None and min_te is not None and max_tr >= min_te:
            fold_chron_ok = False
            chron_violations.append(
                f"{fold.fold_id}:max_train_year({max_tr})>=min_test_year({min_te})"
            )

        tr_inc = set(fold.train_incidents)
        te_inc = set(fold.test_incidents)
        inc_overlap = sorted(tr_inc & te_inc)
        if inc_overlap:
            inc_violations.append(f"{fold.fold_id}:incident_overlap({','.join(inc_overlap)})")

        tr_cpx = set(fold.train_complexes)
        te_cpx = set(fold.test_complexes)
        cpx_overlap = sorted(tr_cpx & te_cpx)
        if cpx_overlap:
            cpx_violations.append(f"{fold.fold_id}:complex_overlap({','.join(cpx_overlap)})")

        n_prior_inc = len(tr_inc)
        if tr_inc and n_prior_inc < min_prior_incidents:
            low_prior_warnings.append(
                f"{fold.fold_id}:only_{n_prior_inc}_prior_incident(s)<{min_prior_incidents}({','.join(sorted(tr_inc))})"
            )

        per_fold[fold.fold_id] = {
            "max_train_year": max_tr,
            "min_test_year": min_te,
            "chronology_ok": fold_chron_ok,
            "n_train_incidents": n_prior_inc,
            "n_test_incidents": len(te_inc),
            "incident_overlap": inc_overlap,
            "complex_overlap": cpx_overlap,
            "below_min_prior_incidents": bool(tr_inc and n_prior_inc < min_prior_incidents),
        }

    passed = not (chron_violations or inc_violations or cpx_violations)
    return FoldChronologyAudit(
        passed=passed,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        n_folds=len(folds),
        min_prior_incidents=min_prior_incidents,
        chronology_violations=chron_violations,
        incident_overlap_violations=inc_violations,
        complex_overlap_violations=cpx_violations,
        low_prior_incident_warnings=low_prior_warnings,
        per_fold=per_fold,
    )


def haversine_km_matrix(
    lat1: ArrayLike,
    lon1: ArrayLike,
    lat2: ArrayLike | None = None,
    lon2: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Compute pairwise great-circle Haversine distance matrix in kilometres."""
    la1 = np.deg2rad(np.asarray(lat1, dtype=np.float64))[:, None]
    lo1 = np.deg2rad(np.asarray(lon1, dtype=np.float64))[:, None]
    if lat2 is None or lon2 is None:
        la2 = la1.T
        lo2 = lo1.T
    else:
        la2 = np.deg2rad(np.asarray(lat2, dtype=np.float64))[None, :]
        lo2 = np.deg2rad(np.asarray(lon2, dtype=np.float64))[None, :]

    dlat = la2 - la1
    dlon = lo2 - lo1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class SpatialBufferAudit(BaseModel):
    """Audit result for train-to-test spatial buffer enforcement (e.g., 25 km)."""

    model_config = ConfigDict(frozen=True)

    min_buffer_km: float
    n_train_stations: int
    n_test_stations: int
    observed_min_distance_km: float | None
    n_violating_pairs: int
    violating_pairs: list[dict[str, Any]] = Field(default_factory=list)
    passed: bool
    status: CheckStatus


def check_spatial_station_buffer(
    train_stations: Sequence[Mapping[str, Any]],
    test_stations: Sequence[Mapping[str, Any]],
    *,
    min_buffer_km: float = 25.0,
    max_reported_pairs: int = 20,
) -> SpatialBufferAudit:
    """Verify every training station is at least ``min_buffer_km`` from every test station."""
    if min_buffer_km < 0.0:
        raise ValueError(f"min_buffer_km must be >= 0, got {min_buffer_km}.")
    if not train_stations or not test_stations:
        return SpatialBufferAudit(
            min_buffer_km=min_buffer_km,
            n_train_stations=len(train_stations),
            n_test_stations=len(test_stations),
            observed_min_distance_km=None,
            n_violating_pairs=0,
            passed=True,
            status=CheckStatus.PASS,
        )

    tr_ids = [str(s["station_id"]) for s in train_stations]
    te_ids = [str(s["station_id"]) for s in test_stations]
    dmat = haversine_km_matrix(
        [float(s["lat"]) for s in train_stations],
        [float(s["lon"]) for s in train_stations],
        [float(s["lat"]) for s in test_stations],
        [float(s["lon"]) for s in test_stations],
    )
    obs_min = float(np.min(dmat))
    bad_tr, bad_te = np.where(dmat < min_buffer_km - 1e-9)
    n_bad = int(len(bad_tr))
    pairs: list[dict[str, Any]] = []
    for i, j in zip(bad_tr[:max_reported_pairs], bad_te[:max_reported_pairs], strict=True):
        pairs.append(
            {
                "train_station_id": tr_ids[int(i)],
                "test_station_id": te_ids[int(j)],
                "distance_km": round(float(dmat[i, j]), 3),
            }
        )
    passed = n_bad == 0
    return SpatialBufferAudit(
        min_buffer_km=min_buffer_km,
        n_train_stations=len(train_stations),
        n_test_stations=len(test_stations),
        observed_min_distance_km=round(obs_min, 3),
        n_violating_pairs=n_bad,
        violating_pairs=pairs,
        passed=passed,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
    )


# ---------------------------------------------------------------------------
# 3. Sentinel-2 BOA Offset, LANDFIRE CH/10, NetCDF Bottom-Up & Wind Rotation
# ---------------------------------------------------------------------------


def detect_s2_processing_baseline(
    stac_item: Mapping[str, Any] | None = None,
    *,
    scene_id: str | None = None,
    processing_baseline: float | str | None = None,
) -> float:
    """Detect Sentinel-2 ESA Processing Baseline (e.g., 4.0, 5.10) from explicit arg, STAC, or ID."""
    if processing_baseline is not None:
        try:
            return float(str(processing_baseline))
        except ValueError:
            pass
    if stac_item is not None:
        props = stac_item.get("properties")
        if isinstance(props, Mapping) and props.get("s2:processing_baseline") is not None:
            try:
                return float(str(props["s2:processing_baseline"]))
            except ValueError:
                pass
    texts: list[str] = []
    if scene_id:
        texts.append(str(scene_id))
    if stac_item is not None:
        if stac_item.get("id"):
            texts.append(str(stac_item["id"]))
        assets = stac_item.get("assets")
        if isinstance(assets, Mapping):
            for asset in assets.values():
                if isinstance(asset, Mapping) and asset.get("href"):
                    texts.append(str(asset["href"]))
                    break
    for txt in texts:
        m = _PB_FILENAME_RE.search(txt)
        if m:
            return float(f"{int(m.group(1))}.{m.group(2)}")
    return 0.0


def _resolve_boa_offset_applied_flag(
    boa_offset_applied: bool | None,
    stac_item: Mapping[str, Any] | None,
) -> bool | None:
    """Resolve ``earthsearch:boa_offset_applied`` / ``boa_offset_applied`` from arg or STAC item."""
    if boa_offset_applied is not None:
        return bool(boa_offset_applied)
    if stac_item is None:
        return None
    props = stac_item.get("properties")
    if isinstance(props, Mapping):
        if "earthsearch:boa_offset_applied" in props:
            return bool(props["earthsearch:boa_offset_applied"])
        if "boa_offset_applied" in props:
            return bool(props["boa_offset_applied"])
    if "earthsearch:boa_offset_applied" in stac_item:
        return bool(stac_item["earthsearch:boa_offset_applied"])
    if "boa_offset_applied" in stac_item:
        return bool(stac_item["boa_offset_applied"])
    return None


def needs_s2_boa_offset_subtraction(
    *,
    processing_baseline: float | str | None = None,
    boa_offset_applied: bool | None = None,
    stac_item: Mapping[str, Any] | None = None,
    scene_id: str | None = None,
) -> bool:
    """Return True iff ESA PB >= 04.00 AND the ``-1000`` BOA offset has NOT already been applied."""
    applied_flag = _resolve_boa_offset_applied_flag(boa_offset_applied, stac_item)
    if applied_flag is True:
        return False
    pb = detect_s2_processing_baseline(
        stac_item,
        scene_id=scene_id,
        processing_baseline=processing_baseline,
    )
    return pb >= S2_PB04_BASELINE


class S2BoaAudit(BaseModel):
    """Audit record for Sentinel-2 BOA offset harmonization."""

    model_config = ConfigDict(frozen=True)

    processing_baseline: float
    boa_offset_applied_flag: bool | None
    subtracted_offset: bool
    detected_scale: str
    offset_value: float


def harmonize_s2_boa_reflectance(
    pixels: ArrayLike,
    *,
    processing_baseline: float | str | None = None,
    boa_offset_applied: bool | None = None,
    stac_item: Mapping[str, Any] | None = None,
    scene_id: str | None = None,
    scale: str = "auto",
    nodata_value: float = 0.0,
    min_positive_dn: float = 1.0,
    max_dn: float = 15000.0,
) -> tuple[NDArray[np.float32], S2BoaAudit]:
    """Harmonize Sentinel-2 L2A reflectance without ever double-subtracting the BOA offset.

    Never subtracts ``-1000`` DN (or ``-0.1`` reflectance) when
    ``earthsearch:boa_offset_applied=True`` or ``boa_offset_applied=True``.
    """
    arr = np.asarray(pixels, dtype=np.float32)
    finite = np.isfinite(arr)
    valid = finite & (arr > float(nodata_value))

    scale_key = str(scale).strip().lower()
    if scale_key == "auto":
        if np.any(valid):
            p99 = float(np.percentile(arr[valid], 99))
            detected_scale = "reflectance_0_1" if p99 <= 2.5 else "dn_10000"
        else:
            detected_scale = "dn_10000"
    elif scale_key in ("dn_10000", "dn", "boa_10000"):
        detected_scale = "dn_10000"
    elif scale_key in ("reflectance_0_1", "reflectance", "0_1"):
        detected_scale = "reflectance_0_1"
    else:
        raise ValueError(f"Unsupported scale {scale!r}; expected 'auto', 'dn_10000', or 'reflectance_0_1'.")

    pb = detect_s2_processing_baseline(
        stac_item,
        scene_id=scene_id,
        processing_baseline=processing_baseline,
    )
    applied_flag = _resolve_boa_offset_applied_flag(boa_offset_applied, stac_item)
    subtract = (applied_flag is not True) and (pb >= S2_PB04_BASELINE)

    if detected_scale == "dn_10000":
        offset = S2_BOA_OFFSET_DN
        floor_pos = float(min_positive_dn)
        hi_clip = float(max_dn)
    else:
        offset = S2_BOA_OFFSET_REFLECTANCE
        floor_pos = float(min_positive_dn) / 10000.0
        hi_clip = float(max_dn) / 10000.0

    if subtract:
        out = np.where(valid, np.clip(np.maximum(arr - offset, floor_pos), 0.0, hi_clip), 0.0).astype(np.float32)
    else:
        out = np.where(valid, np.clip(arr, 0.0, hi_clip), 0.0).astype(np.float32)

    audit = S2BoaAudit(
        processing_baseline=pb,
        boa_offset_applied_flag=applied_flag,
        subtracted_offset=subtract,
        detected_scale=detected_scale,
        offset_value=offset if subtract else 0.0,
    )
    return out, audit


def check_s2_boa_offset_handling(
    *,
    stac_item: Mapping[str, Any] | None = None,
    scene_id: str | None = None,
    processing_baseline: float | str | None = None,
    boa_offset_applied: bool | None = None,
    pipeline_subtracted_offset: bool,
) -> CheckResult:
    """Verify a pipeline neither double-subtracts nor omits the Sentinel-2 PB04+ BOA offset."""
    pb = detect_s2_processing_baseline(
        stac_item,
        scene_id=scene_id,
        processing_baseline=processing_baseline,
    )
    applied_flag = _resolve_boa_offset_applied_flag(boa_offset_applied, stac_item)
    expected_subtract = needs_s2_boa_offset_subtraction(
        processing_baseline=processing_baseline,
        boa_offset_applied=boa_offset_applied,
        stac_item=stac_item,
        scene_id=scene_id,
    )

    if pipeline_subtracted_offset and applied_flag is True:
        return CheckResult(
            check_id="g1_s2_boa_offset",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason="Double-subtracted Sentinel-2 BOA offset when earthsearch:boa_offset_applied=True.",
            details={
                "processing_baseline": pb,
                "boa_offset_applied": applied_flag,
                "expected_subtract": expected_subtract,
                "pipeline_subtracted_offset": pipeline_subtracted_offset,
            },
        )

    if pipeline_subtracted_offset != expected_subtract:
        reason = (
            f"Missing Sentinel-2 PB {pb:.2f} BOA -1000 offset subtraction."
            if expected_subtract
            else f"Unexpected Sentinel-2 BOA offset subtraction on PB {pb:.2f} scene."
        )
        return CheckResult(
            check_id="g1_s2_boa_offset",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=reason,
            details={
                "processing_baseline": pb,
                "boa_offset_applied": applied_flag,
                "expected_subtract": expected_subtract,
                "pipeline_subtracted_offset": pipeline_subtracted_offset,
            },
        )

    return CheckResult(
        check_id="g1_s2_boa_offset",
        family=CheckFamily.G1_INPUTS,
        status=CheckStatus.PASS,
        severity=CheckSeverity.REQUIRED,
        reason=f"Sentinel-2 BOA offset handling verified (PB={pb:.2f}, applied_flag={applied_flag}, subtract={expected_subtract}).",
        details={
            "processing_baseline": pb,
            "boa_offset_applied": applied_flag,
            "expected_subtract": expected_subtract,
            "pipeline_subtracted_offset": pipeline_subtracted_offset,
        },
    )


def check_landfire_ch_decimeter_scaling(
    raw_ch: ArrayLike,
    decoded_ch_m: ArrayLike,
    *,
    max_plausible_tree_height_m: float = 115.0,
    rtol: float = 1e-3,
    atol: float = 0.05,
) -> CheckResult:
    """Verify LANDFIRE Canopy Height (CH) decimeters are properly scaled via ``CH / 10.0``."""
    raw = np.asarray(raw_ch, dtype=np.float64)
    dec = np.asarray(decoded_ch_m, dtype=np.float64)
    if raw.shape != dec.shape:
        raise ValueError(f"raw_ch shape {raw.shape} must match decoded_ch_m shape {dec.shape}.")

    valid = np.isfinite(raw) & np.isfinite(dec) & (raw > 0.0)
    if not np.any(valid):
        return CheckResult(
            check_id="g1_landfire_ch_decimeter_scaling",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.NOT_RUN,
            severity=CheckSeverity.REQUIRED,
            reason="No positive finite LANDFIRE CH values available to verify decimeter scaling.",
        )

    expected = raw[valid] / 10.0
    actual = dec[valid]
    max_abs_err = float(np.max(np.abs(actual - expected)))
    matches_div10 = bool(np.allclose(actual, expected, rtol=rtol, atol=atol))
    max_decoded = float(np.max(actual))
    med_raw = float(np.median(raw[valid]))
    med_dec = float(np.median(actual))

    reasons: list[str] = []
    if not matches_div10:
        reasons.append(
            f"decoded_ch_m_does_not_match_raw_div_10(max_abs_err={max_abs_err:.3f}m,med_raw={med_raw:.2f},med_dec={med_dec:.2f}m)"
        )
    if max_decoded > max_plausible_tree_height_m:
        reasons.append(
            f"implausible_canopy_height_exceeds_{max_plausible_tree_height_m}m(max={max_decoded:.2f}m)"
        )

    passed = len(reasons) == 0
    return CheckResult(
        check_id="g1_landfire_ch_decimeter_scaling",
        family=CheckFamily.G1_INPUTS,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        severity=CheckSeverity.REQUIRED,
        reason="; ".join(reasons)
        if reasons
        else f"LANDFIRE CH decimeter scaling verified (raw median={med_raw:.2f} dm -> {med_dec:.2f} m).",
        details={
            "n_positive": int(np.sum(valid)),
            "raw_ch_median_dm": round(med_raw, 3),
            "decoded_ch_median_m": round(med_dec, 3),
            "max_decoded_ch_m": round(max_decoded, 3),
            "max_abs_err_vs_div10_m": round(max_abs_err, 5),
        },
    )


def _axis_direction(arr: NDArray[np.float64], axis: int) -> str | None:
    if arr.shape[axis] < 2:
        return "trivial"
    diffs = np.diff(arr, axis=axis)
    if bool(np.all(diffs > 0.0)):
        return "ascending"
    if bool(np.all(diffs < 0.0)):
        return "descending"
    return None


def check_netcdf_bottomup_and_axes(
    *,
    gdal_netcdf_bottomup: str | None,
    lat: ArrayLike | None = None,
    lon: ArrayLike | None = None,
    require_lat_direction: str | None = None,
    require_lon_direction: str | None = None,
) -> CheckResult:
    """Verify ``GDAL_NETCDF_BOTTOMUP="NO"`` and strict lat/lon axis monotonicity/orientation."""
    reasons: list[str] = []
    norm_flag = None if gdal_netcdf_bottomup is None else str(gdal_netcdf_bottomup).strip().upper()
    if norm_flag != "NO":
        reasons.append(
            f"GDAL_NETCDF_BOTTOMUP must be 'NO' to prevent silent N-S mirroring, got {gdal_netcdf_bottomup!r}"
        )

    details: dict[str, Any] = {"gdal_netcdf_bottomup": norm_flag}

    if lat is not None:
        lat_arr = np.asarray(lat, dtype=np.float64)
        if lat_arr.ndim not in (1, 2) or not np.all(np.isfinite(lat_arr)):
            reasons.append("latitude_array_invalid_or_nonfinite")
        else:
            lat_dir = _axis_direction(lat_arr, axis=0)
            details["lat_order"] = lat_dir
            if lat_dir is None:
                reasons.append("latitude_axis_not_strictly_monotonic")
            elif require_lat_direction and lat_dir != "trivial" and lat_dir != require_lat_direction.lower():
                reasons.append(
                    f"latitude_orientation_mismatch:expected={require_lat_direction.lower()},got={lat_dir}"
                )

    if lon is not None:
        lon_arr = np.asarray(lon, dtype=np.float64)
        if lon_arr.ndim not in (1, 2) or not np.all(np.isfinite(lon_arr)):
            reasons.append("longitude_array_invalid_or_nonfinite")
        else:
            lon_axis = 1 if lon_arr.ndim == 2 else 0
            lon_dir = _axis_direction(lon_arr, axis=lon_axis)
            details["lon_order"] = lon_dir
            if lon_dir is None:
                reasons.append("longitude_axis_not_strictly_monotonic")
            elif require_lon_direction and lon_dir != "trivial" and lon_dir != require_lon_direction.lower():
                reasons.append(
                    f"longitude_orientation_mismatch:expected={require_lon_direction.lower()},got={lon_dir}"
                )

    passed = len(reasons) == 0
    return CheckResult(
        check_id="g1_netcdf_bottomup_and_axes",
        family=CheckFamily.G1_INPUTS,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        severity=CheckSeverity.REQUIRED,
        reason="; ".join(reasons)
        if reasons
        else "GDAL_NETCDF_BOTTOMUP='NO' and coordinate monotonicity verified.",
        details=details,
    )


def lcc_cone_constant(
    lat_1_deg: float = DEFAULT_HRRR_LAT_1,
    lat_2_deg: float = DEFAULT_HRRR_LAT_2,
) -> float:
    """Compute Lambert Conformal Conic cone constant ``n``."""
    phi1 = math.radians(lat_1_deg)
    phi2 = math.radians(lat_2_deg)
    if abs(lat_1_deg - lat_2_deg) < 1e-9:
        return math.sin(phi1)
    num = math.log(math.cos(phi1) / math.cos(phi2))
    den = math.log(math.tan(math.pi / 4.0 + phi2 / 2.0) / math.tan(math.pi / 4.0 + phi1 / 2.0))
    return num / den


def rotate_lcc_winds_to_earth(
    u_grid: ArrayLike,
    v_grid: ArrayLike,
    lon_deg: ArrayLike,
    *,
    lon_0_deg: float = DEFAULT_HRRR_LON_0,
    lat_1_deg: float = DEFAULT_HRRR_LAT_1,
    lat_2_deg: float = DEFAULT_HRRR_LAT_2,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Rotate LCC grid-relative ``(u_grid, v_grid)`` winds to Earth-relative ``(u_east, v_north, speed)``."""
    ug = np.asarray(u_grid, dtype=np.float64)
    vg = np.asarray(v_grid, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    cone = lcc_cone_constant(lat_1_deg, lat_2_deg)
    gamma_rad = np.deg2rad((lon - float(lon_0_deg)) * cone)
    cg = np.cos(gamma_rad)
    sg = np.sin(gamma_rad)
    u_earth = ug * cg + vg * sg
    v_earth = vg * cg - ug * sg
    speed = np.hypot(u_earth, v_earth)
    return u_earth, v_earth, speed


def check_wind_grid_to_earth_rotation(
    *,
    grid_projection: str,
    wind_reference_frame: str,
    rotation_applied: bool,
    u_grid: ArrayLike | None = None,
    v_grid: ArrayLike | None = None,
    u_earth: ArrayLike | None = None,
    v_earth: ArrayLike | None = None,
    lon_deg: ArrayLike | None = None,
    lon_0_deg: float = DEFAULT_HRRR_LON_0,
    lat_1_deg: float = DEFAULT_HRRR_LAT_1,
    lat_2_deg: float = DEFAULT_HRRR_LAT_2,
    atol: float = 1e-3,
) -> CheckResult:
    """Verify projected NWP winds (e.g., HRRR LCC) are properly rotated to Earth-relative coordinates."""
    proj_norm = grid_projection.strip().lower()
    frame_norm = wind_reference_frame.strip().lower()
    requires_rotation = proj_norm in {"lcc", "lambert_conformal_conic", "hrrr_lcc", "polar_stereographic"}

    reasons: list[str] = []
    details: dict[str, Any] = {
        "grid_projection": grid_projection,
        "wind_reference_frame": wind_reference_frame,
        "rotation_applied": rotation_applied,
        "requires_rotation": requires_rotation,
    }

    if requires_rotation:
        if not rotation_applied:
            reasons.append(
                f"projected_grid_winds_unrotated:projection={grid_projection} requires meridian-convergence rotation"
            )
        if frame_norm not in {"earth_relative", "earth", "geographic"}:
            reasons.append(
                f"wind_reference_frame_not_earth_relative:got={wind_reference_frame!r}"
            )

    if (
        u_grid is not None
        and v_grid is not None
        and u_earth is not None
        and v_earth is not None
        and lon_deg is not None
    ):
        exp_u, exp_v, exp_spd = rotate_lcc_winds_to_earth(
            u_grid,
            v_grid,
            lon_deg,
            lon_0_deg=lon_0_deg,
            lat_1_deg=lat_1_deg,
            lat_2_deg=lat_2_deg,
        )
        act_u = np.asarray(u_earth, dtype=np.float64)
        act_v = np.asarray(v_earth, dtype=np.float64)
        act_spd = np.hypot(act_u, act_v)
        max_u_err = float(np.max(np.abs(act_u - exp_u)))
        max_v_err = float(np.max(np.abs(act_v - exp_v)))
        max_spd_err = float(np.max(np.abs(act_spd - exp_spd)))
        details.update(
            {
                "max_u_earth_err": round(max_u_err, 6),
                "max_v_earth_err": round(max_v_err, 6),
                "max_speed_conservation_err": round(max_spd_err, 6),
            }
        )
        if max_u_err > atol or max_v_err > atol:
            reasons.append(
                f"wind_rotation_numeric_mismatch:max_u_err={max_u_err:.5f},max_v_err={max_v_err:.5f}>{atol}"
            )
        if max_spd_err > atol:
            reasons.append(
                f"wind_rotation_failed_speed_conservation:max_spd_err={max_spd_err:.5f}>{atol}"
            )

    passed = len(reasons) == 0
    return CheckResult(
        check_id="g1_wind_grid_to_earth_rotation",
        family=CheckFamily.G1_INPUTS,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        severity=CheckSeverity.REQUIRED,
        reason="; ".join(reasons)
        if reasons
        else f"Wind grid-to-earth rotation verified ({grid_projection} -> {wind_reference_frame}).",
        details=details,
    )
