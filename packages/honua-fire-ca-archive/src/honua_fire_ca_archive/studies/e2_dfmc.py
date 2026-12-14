"""Study E2: 15-Episode California DFMC — Hourly Weather (HRRR) vs GOES LST.

Implements Plan v4 Section 3 (E2) and Section 6 (E2 attribution negative controls):
- Reconciles station IDs, UTC timestamps, time zones, LANDFIRE decimeter CH / 10
  scaling, and sensor quality exclusions (specifically ``PPEC1`` stuck-zero
  anemometer and ``BVRC1`` +23%/hr DFMC spike) with explicit sensitivity to
  exclusions reported.
- Strictly separates Protocol A (15-episode LOEO) vs Protocol B (prior years
  only ``source_year < target_year`` + 25 km station buffer, 8 2021-25 episodes;
  6 coastal episodes separated), ``f00`` analysis vs ``f01`` forecast,
  ``hgbr`` vs ``ridge``, and ``pooled`` vs ``equal_episode`` RMSE.
- Runs the 2 explicit comparisons per eligible protocol:
  (1) Hourly HRRR baseline vs 1-day-lagged GridMET baseline,
  (2) Hourly HRRR + GOES vs matched Hourly HRRR baseline,
  plus a separate seeded whole-day trajectory-preserving shuffle placebo audit.
- Rejects protocol, subset, HRRR product, learner, comparator, or aggregation
  substitutions cleanly via immutable ``EvaluationContract.assert_comparable``.
- Zero network or AWS calls; reads only local archived datasets.
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.checks.causality import (
    ClockCheckResult,
    FoldChronologyAudit,
    FoldSpecification,
    SourceClockRecord,
    SpatialBufferAudit,
    check_landfire_ch_decimeter_scaling,
    check_per_fold_chronology_and_separation,
    check_source_clock,
    check_spatial_station_buffer,
    haversine_km_matrix,
)
from honua_fire.checks.placebos import (
    WholeDayShuffleContinuityAudit,
    audit_whole_day_shuffle_continuity,
    shuffle_whole_day_trajectories_continuous,
)
from honua_fire.claims import DiscrepancyRecord
from honua_fire.contracts import (
    ApplicabilityEvaluation,
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
    ClaimState,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
    default_applicability_matrix,
    sha256_canonical,
)
from honua_fire.governance import audit_stuck_sensors
from honua_fire.metrics.typed_metrics import (
    ClaimDecision,
    PairedClusterBootstrapResult,
    evaluate_claim_decision,
    paired_cluster_bootstrap_equal,
    paired_cluster_bootstrap_pooled,
)

ProtocolName = Literal["protocol_a_loeo_n15", "protocol_b_forward_25km_n8"]
SubsetName = Literal["all_episodes", "coastal_lt35km"]
HrrrProduct = Literal["f00", "f01"]
LearnerName = Literal["hgbr", "ridge"]
AggregationName = Literal["equal_episode", "pooled"]
ComparisonKind = Literal[
    "hourly_hrrr_vs_daily_gridmet",
    "hrrr_plus_goes_vs_hrrr_base",
    "hrrr_plus_goes_vs_wholeday_placebo",
]


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(ok):
        return None
    return float(np.sqrt(np.mean((yp[ok] - yt[ok]) ** 2)))


def _coerce_finite_metric(val: float | None) -> float:
    """Preserve legitimate 0.0 values while mapping None / non-finite metrics to NaN."""
    if val is None:
        return math.nan
    fval = float(val)
    return fval if math.isfinite(fval) else math.nan


PROTOCOL_B_REPORT = "w5_decisive_tests/dfmc_hourly_weather/dfmc_hourly_weather_report.md"


def _resolve_e2_paths(archive_root: Path) -> dict[str, Path]:
    root = Path(archive_root).expanduser().resolve()
    w5 = root / "w5_decisive_tests" / "dfmc_hourly_weather"
    w2 = root / "w2_coastal_thermal" / "data"
    return {
        "w5_dir": w5,
        "loeo_preds": w5 / "data" / "loeo_predictions_hourly_hrrr.csv.gz",
        "results_json": w5 / "results.json",
        "hrrr_geom": w5 / "data" / "hrrr_station_geometry.csv",
        "w2_dataset": w2 / "dataset.csv.gz",
        "w2_goes_grid": w2 / "goes_hourly_grid.csv.gz",
        "w2_collection_audit": w2 / "collection_audit.json",
    }


def build_e2_contract(
    *,
    protocol: ProtocolName,
    subset: SubsetName,
    hrrr_product: HrrrProduct,
    learner: LearnerName,
    aggregation: AggregationName,
    comparison: ComparisonKind,
    episode_ids: tuple[str, ...],
    truth_hash: str,
    exclusions: dict[str, str],
    candidate_features: dict[str, Any] | None = None,
    seed: int = 20261213,
    n_bootstrap: int = 1000,
) -> EvaluationContract:
    """Create an immutable EvaluationContract binding every E2 protocol, product, learner, and metric axis."""
    comparator_map: dict[ComparisonKind, tuple[str, str]] = {
        "hourly_hrrr_vs_daily_gridmet": (f"daily_gridmet_1d_lag_{learner}", "v2.lagged_daily"),
        "hrrr_plus_goes_vs_hrrr_base": (f"hourly_hrrr_{hrrr_product}_base_{learner}", f"v5.hrrr_{hrrr_product}"),
        "hrrr_plus_goes_vs_wholeday_placebo": (
            f"hourly_hrrr_{hrrr_product}_shuf_wd_{learner}",
            f"v5.hrrr_{hrrr_product}.shuf_wd",
        ),
    }
    comparator_id, comparator_ver = comparator_map[comparison]

    is_forward = protocol == "protocol_b_forward_25km_n8"
    folds_desc = (
        "forward_in_time_source_year_lt_target_year_2021_2025"
        if is_forward
        else "leave_one_episode_out_15_episodes"
    )
    spatial_buf = "25km_station_buffer" if is_forward else "disjoint_episode_stations_0km"
    avail_mode = (
        AvailabilityMode.MODELLED_LATENCY
        if hrrr_product == "f01"
        else AvailabilityMode.UNKNOWN
    )
    cutoff_desc = (
        "valid_utc=floor(t_obs_utc,1h);init_utc=valid_utc-1h(f01_forecast)"
        if hrrr_product == "f01"
        else "valid_utc=floor(t_obs_utc,1h);init_utc=valid_utc(f00_analysis)"
    )
    horizon_desc = "1h_forecast_f01" if hrrr_product == "f01" else "0h_analysis_f00"
    required_level = EvidenceLevel.L2_METRIC_REPLAY

    contract_id = f"e2.{protocol}.{subset}.{hrrr_product}.{learner}.{aggregation}.{comparison}"
    return EvaluationContract(
        contract_id=contract_id,
        study_id="E2_DFMC_HOURLY_WEATHER_VS_GOES",
        population=PopulationContract(
            task="e2_dfmc",
            endpoint="dfmc_10h_pct",
            label_version="raws_cs506_10hr_v2",
            ordered_unit_ids=tuple(sorted(episode_ids)),
            truth_hash=truth_hash,
            eligible_roster=tuple(sorted(episode_ids)),
            exclusions=exclusions,
            missing_data_rules="complete_case_finite_dfmc_and_predictions",
            coverage_policy="100pct_eval_hours_for_hrrr_f00_and_f01",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario=f"{protocol}:{subset}",
            prediction_origin_per_unit="hourly_raws_timestamp_utc",
            cutoff=cutoff_desc,
            horizon=horizon_desc,
            product_vintage=f"hrrr_{hrrr_product}_3km_goes17_18_lst",
            availability_mode=avail_mode,
            folds=folds_desc,
            incident_groups=tuple(sorted(episode_ids)),
            spatial_buffers=spatial_buf,
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version=comparator_ver,
            operating_budget="continuous_hourly_dfmc_regression",
            tie_rule="deterministic_episode_id_order",
            thresholds={"coast_threshold_km": 35.0},
            abstention_policy="none",
            fallback_policy="none",
            minimum_meaningful_effect=0.0,
        ),
        inference=InferenceContract(
            metric_version="rmse_pp_v1",
            units="percentage_points_dfmc",
            direction=MetricDirection.LOWER_IS_BETTER,
            weights="equal_episode" if aggregation == "equal_episode" else "row_pooled",
            aggregation=aggregation,
            resampling_unit="episode_id",
            seed=seed,
            n_bootstrap=n_bootstrap,
            interval_method="paired_cluster_bootstrap",
            test_family="directional",
            multiplicity_policy="exploratory_unadjusted",
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=(
                "g1_inputs_sensor_qc_and_rights",
                "g3_availability_forecast_vs_obs_clock",
                "g4_leakage_split_and_buffer",
                "g5_comparison_protocol_and_baseline",
                "g6_interpretation_whole_day_placebo",
            ),
            required_evidence_level=required_level,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features=candidate_features,
    )


class E2ArmComparisonResult(BaseModel):
    """Result for a single explicitly contracted E2 comparison."""

    model_config = ConfigDict(frozen=True)

    comparison_id: str
    protocol: ProtocolName
    subset: SubsetName
    hrrr_product: HrrrProduct
    learner: LearnerName
    aggregation: AggregationName
    comparison: ComparisonKind
    is_placebo: bool
    evidence_level: EvidenceLevel
    contract: EvaluationContract
    contract_sha256: str
    n_episodes: int
    n_hours: int
    candidate_rmse: float | None
    baseline_rmse: float | None
    delta_rmse: float | None
    relative_reduction_pct: float | None
    ci95_low: float | None
    ci95_high: float | None
    wins: int | None = None
    losses: int | None = None
    ties: int | None = None
    bootstrap: PairedClusterBootstrapResult | None = None
    claim: ClaimDecision
    historical_reference_note: str = ""


class E2ReconciliationReport(BaseModel):
    """Station, timestamp, timezone, LANDFIRE scaling, and sensor-exclusion audit for E2."""

    model_config = ConfigDict(frozen=True)

    n_episodes: int
    n_stations_active: int
    n_coastal_stations: int
    n_inland_stations: int
    n_station_hours: int
    n_duplicate_station_timestamps: int
    all_timestamps_utc: bool
    n_excluded_in_collection_audit: int
    bvrc1_excluded_in_archive: bool
    bvrc1_exclusion_reasons: list[str] = Field(default_factory=list)
    ppec1_present_in_active_dfmc: bool
    ppec1_stuck_zero_wind_detected: bool
    ppec1_wind_zero_fraction: float | None = None
    ppec1_dfmc_hours: int = 0
    dfmc_sensor_qc_flagged: list[str] = Field(default_factory=list)
    wind_sensor_qc_flagged: list[str] = Field(default_factory=list)
    landfire_ch_check: CheckResult
    ppec1_exclusion_sensitivity: dict[str, Any] = Field(default_factory=dict)


class E2ProtocolBAudit(BaseModel):
    """Per-fold chronology and 25 km spatial buffer audit for Protocol B (2021-2025)."""

    model_config = ConfigDict(frozen=True)

    n_target_episodes_all: int
    n_target_episodes_coastal: int
    target_episodes_all: list[str]
    target_episodes_coastal: list[str]
    chronology_audit: FoldChronologyAudit
    min_observed_buffer_km: float | None
    all_folds_buffer_pass: bool
    per_fold_buffer: dict[str, SpatialBufferAudit]
    discrepancy_notes: list[str] = Field(default_factory=list)
    pooled_discrepancies: list[DiscrepancyRecord] = Field(default_factory=list)


class E2StudyReport(BaseModel):
    """Complete auditable M1 report for Study E2."""

    model_config = ConfigDict(frozen=True)

    study_id: str = "E2"
    reconciliation: E2ReconciliationReport
    clock_checks: dict[str, ClockCheckResult]
    placebo_continuity_audit: WholeDayShuffleContinuityAudit | None = None
    protocol_b_audit: E2ProtocolBAudit
    comparisons: list[E2ArmComparisonResult]
    placebo_comparisons: list[E2ArmComparisonResult]
    applicability: ApplicabilityEvaluation
    check_results: list[CheckResult]

    def get_comparison(
        self,
        *,
        protocol: ProtocolName,
        subset: SubsetName,
        hrrr_product: HrrrProduct,
        learner: LearnerName,
        aggregation: AggregationName,
        comparison: ComparisonKind,
    ) -> E2ArmComparisonResult:
        """Retrieve a specific contracted comparison by its exact keys."""
        pool = self.placebo_comparisons if comparison == "hrrr_plus_goes_vs_wholeday_placebo" else self.comparisons
        for item in pool:
            if (
                item.protocol == protocol
                and item.subset == subset
                and item.hrrr_product == hrrr_product
                and item.learner == learner
                and item.aggregation == aggregation
                and item.comparison == comparison
            ):
                return item
        raise KeyError(
            f"No E2 comparison found for {(protocol, subset, hrrr_product, learner, aggregation, comparison)}."
        )


def assert_e2_comparable(
    left: E2ArmComparisonResult,
    right: E2ArmComparisonResult,
) -> None:
    """Enforce strict contract identity before comparing two E2 evaluations.

    Cleanly raises ``ContractMismatchError`` with field-level differences whenever
    protocol (A vs B), subset (all vs coastal), HRRR product (f00 vs f01),
    learner (HGBR vs Ridge), comparator, or aggregation (pooled vs equal-episode)
    is substituted.
    """
    left.contract.assert_comparable(right.contract)


def _compute_ppec1_sensitivity(loeo_df: pd.DataFrame) -> dict[str, Any]:
    """Compare Protocol A RMSE and GOES-vs-Base delta with vs without PPEC1."""
    out: dict[str, Any] = {}
    has_ppec = loeo_df["station_id"].astype(str) == "PPEC1"
    n_ppec = int(has_ppec.sum())
    out["n_ppec1_rows"] = n_ppec
    if n_ppec == 0:
        return out

    sub_no_ppec = loeo_df.loc[~has_ppec].reset_index(drop=True)
    for prod in ("f00", "f01"):
        for learner in ("hgbr", "ridge"):
            base_col = f"hrrr_{prod}_{learner}_base"
            goes_col = f"hrrr_{prod}_{learner}_goes"
            daily_col = f"daily_{learner}_base"
            if not all(c in loeo_df.columns for c in (base_col, goes_col, daily_col)):
                continue

            def _stats(
                frame: pd.DataFrame,
                *,
                b_col: str = base_col,
                g_col: str = goes_col,
                d_col: str = daily_col,
            ) -> dict[str, float]:
                y = frame["dfmc_10h_pct"].to_numpy(dtype=np.float64)
                pb = frame[b_col].to_numpy(dtype=np.float64)
                pg = frame[g_col].to_numpy(dtype=np.float64)
                pd_ = frame[d_col].to_numpy(dtype=np.float64)
                ep = frame["episode_id"].astype(str).to_numpy()

                def _eq(pred: np.ndarray) -> float:
                    vals = [
                        float(np.sqrt(np.mean((pred[ep == e] - y[ep == e]) ** 2)))
                        for e in sorted(set(ep.tolist()))
                    ]
                    return float(np.mean(vals))

                b_pool = float(np.sqrt(np.mean((pb - y) ** 2)))
                g_pool = float(np.sqrt(np.mean((pg - y) ** 2)))
                d_pool = float(np.sqrt(np.mean((pd_ - y) ** 2)))
                b_eq = _eq(pb)
                g_eq = _eq(pg)
                return {
                    "daily_pooled": round(d_pool, 4),
                    "hrrr_base_pooled": round(b_pool, 4),
                    "hrrr_goes_pooled": round(g_pool, 4),
                    "delta_goes_minus_base_pooled": round(g_pool - b_pool, 4),
                    "hrrr_base_equal_episode": round(b_eq, 4),
                    "hrrr_goes_equal_episode": round(g_eq, 4),
                    "delta_goes_minus_base_equal_episode": round(g_eq - b_eq, 4),
                }

            w_inc = _stats(loeo_df)
            w_exc = _stats(sub_no_ppec)
            out[f"{prod}_{learner}"] = {
                "with_ppec1": w_inc,
                "without_ppec1": w_exc,
                "shift_delta_goes_eq_ep": round(
                    w_exc["delta_goes_minus_base_equal_episode"]
                    - w_inc["delta_goes_minus_base_equal_episode"],
                    4,
                ),
            }
    return out


def reconcile_e2_stations_and_qc(
    archive_root: str | Path,
    *,
    loeo_df: pd.DataFrame | None = None,
    dataset_df: pd.DataFrame | None = None,
) -> E2ReconciliationReport:
    """Reconcile E2 station IDs, UTC timestamps, LANDFIRE scaling, and PPEC1/BVRC1 sensor QC."""
    paths = _resolve_e2_paths(Path(archive_root))
    if dataset_df is None:
        dataset_df = pd.read_csv(
            paths["w2_dataset"],
            usecols=[
                "episode_id",
                "station_id",
                "time_utc",
                "lat",
                "lon",
                "dist_coast_km",
                "dfmc_10h_pct",
                "wind_ms",
                "lf_canopy_height_m",
                "lf_ch_raw_unscaled",
            ],
        )
    if loeo_df is None:
        loeo_df = pd.read_csv(paths["loeo_preds"])

    # Verify UTC timestamps and duplicate (station_id, time_utc) keys
    raw_ts = dataset_df["time_utc"].astype(str)
    all_utc = bool(raw_ts.str.endswith(("Z", "+00:00")).all())
    parsed_ts = pd.to_datetime(raw_ts, utc=True)
    n_dups = int(dataset_df.assign(_t=parsed_ts).duplicated(subset=["station_id", "_t"]).sum())

    # Inspect collection_audit.json for archived QA exclusions (including BVRC1)
    audit_json = json.loads(paths["w2_collection_audit"].read_text(encoding="utf-8"))
    qa_summary = audit_json.get("sensor_qa_summary", {})
    excluded_map = qa_summary.get("excluded_stations", {})
    bvrc_entry = None
    for k, v in excluded_map.items():
        if "BVRC1" in str(k) or str(v.get("station_id", "")) == "BVRC1":
            bvrc_entry = v
            break

    # Run governance sensor QC on active DFMC and anemometer wind_ms
    dfmc_qc = audit_stuck_sensors(
        dataset_df,
        station_col="station_id",
        time_col="time_utc",
        value_col="dfmc_10h_pct",
        min_stuck_run=24,
        max_zero_fraction=0.25,
        spike_abs_threshold=50.0,
        spike_delta_threshold=12.0,
    )
    wind_qc = audit_stuck_sensors(
        dataset_df,
        station_col="station_id",
        time_col="time_utc",
        value_col="wind_ms",
        min_stuck_run=24,
        max_zero_fraction=0.95,
        spike_abs_threshold=80.0,
        spike_delta_threshold=40.0,
    )

    ppec_rows = dataset_df[dataset_df["station_id"].astype(str) == "PPEC1"]
    ppec_present = len(ppec_rows) > 0
    ppec_wind_info = wind_qc["per_station_summary"].get("PPEC1", {})
    ppec_stuck_wind = "PPEC1" in wind_qc["stuck_stations"]

    # LANDFIRE CH decimeter scaling check: verify exact raw_ch -> ch/10 in collection_audit
    # AND confirm dataset.csv.gz effective height max(ch/10, evh, 0.3) is bounded below 80 m cap.
    lf_audit = audit_json.get("landfire_scaling_audit", {})
    lf_raw_meds = [
        float(v["raw_ch_median"])
        for v in lf_audit.values()
        if isinstance(v, dict) and v.get("raw_ch_median") is not None
    ]
    lf_dec_meds = [
        float(v["decoded_ch_m_median"])
        for v in lf_audit.values()
        if isinstance(v, dict) and v.get("decoded_ch_m_median") is not None
    ]
    if lf_raw_meds and len(lf_raw_meds) == len(lf_dec_meds):
        lf_check = check_landfire_ch_decimeter_scaling(
            lf_raw_meds,
            lf_dec_meds,
            atol=0.05,
        )
        # Also verify dataset effective canopy height is never unscaled decimeters (capped/implausible)
        eff_h = dataset_df["lf_canopy_height_m"].to_numpy(dtype=np.float64)
        raw_ch = dataset_df["lf_ch_raw_unscaled"].to_numpy(dtype=np.float64)
        eff_ok = bool(
            np.all(np.isfinite(eff_h))
            and float(np.max(eff_h)) < 80.0
            and np.all(eff_h + 0.05 >= raw_ch / 10.0)
        )
        if not eff_ok:
            lf_check = CheckResult(
                check_id="g1_landfire_ch_decimeter_scaling",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.FAIL,
                severity=CheckSeverity.REQUIRED,
                reason="Effective lf_canopy_height_m violated max(ch/10, evh, 0.3) < 80m bound.",
                details=lf_check.details,
            )
    else:
        lf_check = check_landfire_ch_decimeter_scaling(
            dataset_df["lf_ch_raw_unscaled"].to_numpy(dtype=np.float64),
            dataset_df["lf_canopy_height_m"].to_numpy(dtype=np.float64),
        )

    st_coast = dataset_df.groupby("station_id")["dist_coast_km"].first()
    n_coastal = int((st_coast < 35.0).sum())
    n_inland = int((st_coast >= 35.0).sum())

    return E2ReconciliationReport(
        n_episodes=int(dataset_df["episode_id"].nunique()),
        n_stations_active=int(dataset_df["station_id"].nunique()),
        n_coastal_stations=n_coastal,
        n_inland_stations=n_inland,
        n_station_hours=int(len(dataset_df)),
        n_duplicate_station_timestamps=n_dups,
        all_timestamps_utc=all_utc,
        n_excluded_in_collection_audit=int(qa_summary.get("n_excluded_stations", len(excluded_map))),
        bvrc1_excluded_in_archive=bvrc_entry is not None,
        bvrc1_exclusion_reasons=list(bvrc_entry.get("exclusion_reasons", [])) if bvrc_entry else [],
        ppec1_present_in_active_dfmc=ppec_present,
        ppec1_stuck_zero_wind_detected=ppec_stuck_wind,
        ppec1_wind_zero_fraction=ppec_wind_info.get("zero_fraction"),
        ppec1_dfmc_hours=int(len(ppec_rows)),
        dfmc_sensor_qc_flagged=dfmc_qc["flagged_stations"],
        wind_sensor_qc_flagged=wind_qc["flagged_stations"],
        landfire_ch_check=lf_check,
        ppec1_exclusion_sensitivity=_compute_ppec1_sensitivity(loeo_df),
    )


def _audit_protocol_b_splits(
    dataset_df: pd.DataFrame,
    *,
    buffer_km: float = 25.0,
    min_target_year: int = 2021,
) -> E2ProtocolBAudit:
    """Verify Protocol B per-fold chronology and 25 km spatial buffer directly on station metadata."""
    ts = pd.to_datetime(dataset_df["time_utc"], utc=True)
    df_meta = dataset_df[["episode_id", "station_id", "lat", "lon", "dist_coast_km"]].copy()
    df_meta["year"] = ts.dt.year.astype(int)

    st_ep = (
        df_meta.groupby(["episode_id", "station_id"], as_index=False)
        .agg(lat=("lat", "first"), lon=("lon", "first"), year=("year", "first"), dist_coast_km=("dist_coast_km", "first"))
    )

    ep_years = st_ep.groupby("episode_id")["year"].first().to_dict()
    target_eps = sorted(ep for ep, yr in ep_years.items() if yr >= min_target_year)
    coastal_eps = sorted(
        ep
        for ep in target_eps
        if bool((st_ep.loc[st_ep["episode_id"] == ep, "dist_coast_km"] < 35.0).any())
    )

    folds: list[FoldSpecification] = []
    per_fold_buf: dict[str, SpatialBufferAudit] = {}
    min_obs_km: float | None = None

    for ep in target_eps:
        tgt_yr = int(ep_years[ep])
        te_st = st_ep[st_ep["episode_id"] == ep]
        prior_st = st_ep[st_ep["year"] < tgt_yr]

        dmat = haversine_km_matrix(
            prior_st["lat"].to_numpy(dtype=np.float64),
            prior_st["lon"].to_numpy(dtype=np.float64),
            te_st["lat"].to_numpy(dtype=np.float64),
            te_st["lon"].to_numpy(dtype=np.float64),
        )
        nearest_km = dmat.min(axis=1)
        kept_tr = prior_st.loc[nearest_km >= buffer_km]

        tr_records = kept_tr[["station_id", "lat", "lon"]].to_dict(orient="records")
        te_records = te_st[["station_id", "lat", "lon"]].to_dict(orient="records")
        buf_audit = check_spatial_station_buffer(tr_records, te_records, min_buffer_km=buffer_km)
        per_fold_buf[ep] = buf_audit
        if buf_audit.observed_min_distance_km is not None:
            if min_obs_km is None or buf_audit.observed_min_distance_km < min_obs_km:
                min_obs_km = buf_audit.observed_min_distance_km

        folds.append(
            FoldSpecification(
                fold_id=ep,
                train_years=tuple(sorted(set(kept_tr["year"].astype(int).tolist()))),
                test_years=(tgt_yr,),
                train_incidents=tuple(sorted(set(kept_tr["episode_id"].astype(str).tolist()))),
                test_incidents=(ep,),
            )
        )

    chron_audit = check_per_fold_chronology_and_separation(folds, min_prior_incidents=2)
    all_buf_ok = all(a.passed for a in per_fold_buf.values())

    return E2ProtocolBAudit(
        n_target_episodes_all=len(target_eps),
        n_target_episodes_coastal=len(coastal_eps),
        target_episodes_all=target_eps,
        target_episodes_coastal=coastal_eps,
        chronology_audit=chron_audit,
        min_observed_buffer_km=min_obs_km,
        all_folds_buffer_pass=all_buf_ok,
        per_fold_buffer=per_fold_buf,
    )


def _run_placebo_continuity_sample(
    goes_grid_path: Path,
    dataset_df: pd.DataFrame,
    *,
    seed: int = 101,
    max_stations: int = 12,
) -> WholeDayShuffleContinuityAudit | None:
    """Run our continuous whole-day shuffle on real archived GOES trajectories and audit continuity."""
    if not goes_grid_path.exists():
        return None
    gdf = pd.read_csv(goes_grid_path)
    lon_map = dataset_df.groupby("station_id")["lon"].first().to_dict()
    stations = sorted(set(gdf["station_id"].astype(str)) & set(lon_map.keys()))[:max_stations]
    sub = gdf[gdf["station_id"].astype(str).isin(stations)].copy()
    sub["time_utc"] = pd.to_datetime(sub["time_utc"], utc=True)
    sub = sub.sort_values(["station_id", "time_utc"]).reset_index(drop=True)

    shuf_all = np.full(len(sub), np.nan, dtype=np.float64)
    donor_all = np.full(len(sub), -1, dtype=np.int64)
    for sid, grp in sub.groupby("station_id", sort=False):
        s_arr, d_arr = shuffle_whole_day_trajectories_continuous(
            grp["time_utc"].tolist(),
            float(lon_map[str(sid)]),
            grp["lst_clear_raw"].to_numpy(dtype=np.float64),
            seed=seed,
        )
        shuf_all[grp.index] = s_arr
        donor_all[grp.index] = d_arr

    return audit_whole_day_shuffle_continuity(
        times_utc=sub["time_utc"].tolist(),
        station_ids=sub["station_id"].astype(str).tolist(),
        raw_values=sub["lst_clear_raw"].to_numpy(dtype=np.float64),
        shuffled_values=shuf_all,
        donor_ids=donor_all,
        local_days=sub["local_day"].astype(str).tolist() if "local_day" in sub.columns else None,
        eval_mask=(sub["is_eval_row"].to_numpy() == 1) if "is_eval_row" in sub.columns else None,
        seed=seed,
    )


def _protocol_a_truth(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize the keyed observations and the coastal subset variable before G5."""
    keys = ["station_id", "time_utc"]
    measurements = ["dfmc_10h_pct", "dist_coast_km"]
    truth = frame[[*keys, "episode_id", *measurements]].copy()
    truth["time_utc"] = pd.to_datetime(truth["time_utc"], utc=True)
    if truth.isna().any().any() or not np.isfinite(truth[measurements]).all().all():
        raise ValueError("E2 missing station-hour key, episode, target, or coast distance.")
    if truth.duplicated(keys).any():
        raise ValueError("E2 duplicate station-hour observation.")
    if truth.groupby("station_id")["episode_id"].nunique().gt(1).any():
        raise ValueError("E2 Protocol A requires disjoint station IDs across episodes.")
    return truth.sort_values(keys).reset_index(drop=True)


def _protocol_a_truth_hash(truth: pd.DataFrame) -> str:
    keyed = truth.assign(time_utc=truth["time_utc"].astype(str))
    return sha256_canonical(keyed.to_dict("list"))


def _evaluate_protocol_a_comparison(
    sub_df: pd.DataFrame,
    *,
    subset: SubsetName,
    hrrr_product: HrrrProduct,
    learner: LearnerName,
    aggregation: AggregationName,
    comparison: ComparisonKind,
    cand_col: str,
    base_col: str,
    exclusions: dict[str, str],
    required_checks: dict[str, CheckStatus],
    n_bootstrap: int,
    seed: int,
    truth_hash: str | None = None,
) -> E2ArmComparisonResult:
    ep_ids = tuple(sorted(sub_df["episode_id"].astype(str).unique().tolist()))
    y = sub_df["dfmc_10h_pct"].to_numpy(dtype=np.float64)
    p_cand = sub_df[cand_col].to_numpy(dtype=np.float64)
    p_base = sub_df[base_col].to_numpy(dtype=np.float64)
    ep_arr = sub_df["episode_id"].astype(str).to_numpy()

    if truth_hash is None:
        # Direct metric-only calls may supply a synthetic frame with no station metadata.
        if {"station_id", "time_utc", "dist_coast_km"}.issubset(sub_df):
            truth_hash = _protocol_a_truth_hash(_protocol_a_truth(sub_df))
        else:
            truth_hash = sha256_canonical(list(zip(ep_arr.tolist(), y.tolist(), strict=True)))
    contract = build_e2_contract(
        protocol="protocol_a_loeo_n15",
        subset=subset,
        hrrr_product=hrrr_product,
        learner=learner,
        aggregation=aggregation,
        comparison=comparison,
        episode_ids=ep_ids,
        truth_hash=truth_hash,
        exclusions=exclusions,
        candidate_features={"candidate_arm": cand_col, "baseline_arm": base_col},
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    paired_finite = np.isfinite(y) & np.isfinite(p_cand) & np.isfinite(p_base)
    if aggregation == "equal_episode":
        cand_ep_vals: list[float] = []
        base_ep_vals: list[float] = []
        for e in ep_ids:
            ep_mask = (ep_arr == e) & paired_finite
            cand_ep_vals.append(_coerce_finite_metric(_rmse(y[ep_mask], p_cand[ep_mask])))
            base_ep_vals.append(_coerce_finite_metric(_rmse(y[ep_mask], p_base[ep_mask])))
        boot = paired_cluster_bootstrap_equal(
            cluster_ids=ep_ids,
            candidate_values=cand_ep_vals,
            baseline_values=base_ep_vals,
            metric_name="rmse_equal_episode",
            units="percentage_points_dfmc",
            higher_is_better=False,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    else:
        boot = paired_cluster_bootstrap_pooled(
            cluster_ids=ep_arr[paired_finite].tolist(),
            y_true=y[paired_finite],
            candidate_pred=p_cand[paired_finite],
            baseline_pred=p_base[paired_finite],
            metric_fn=_rmse,
            metric_name="rmse_pooled",
            units="percentage_points_dfmc",
            higher_is_better=False,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    rel_pct: float | None = None
    if boot.native_baseline is not None and boot.native_baseline != 0.0 and boot.native_diff is not None:
        rel_pct = round(100.0 * (-boot.native_diff) / boot.native_baseline, 3)

    claim = evaluate_claim_decision(
        claim_id=contract.contract_id,
        required_checks=required_checks,
        has_observed_truth=True,
        oriented_effect=boot.oriented_effect,
        ci_low=boot.oriented_ci_low,
        ci_high=boot.oriented_ci_high,
        primary_rule="directional",
        decision_threshold=0.0,
        n_independent_units=boot.n_valid_clusters,
        min_independent_units=contract.inference.minimum_independent_units,
        is_exploratory=True,
    )

    return E2ArmComparisonResult(
        comparison_id=contract.contract_id,
        protocol="protocol_a_loeo_n15",
        subset=subset,
        hrrr_product=hrrr_product,
        learner=learner,
        aggregation=aggregation,
        comparison=comparison,
        is_placebo=(comparison == "hrrr_plus_goes_vs_wholeday_placebo"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        contract=contract,
        contract_sha256=contract.sha256(),
        n_episodes=len(ep_ids),
        n_hours=int(len(sub_df)),
        candidate_rmse=round(boot.native_candidate, 4) if boot.native_candidate is not None else None,
        baseline_rmse=round(boot.native_baseline, 4) if boot.native_baseline is not None else None,
        delta_rmse=round(boot.native_diff, 4) if boot.native_diff is not None else None,
        relative_reduction_pct=rel_pct,
        ci95_low=round(boot.native_ci_low, 4) if boot.native_ci_low is not None else None,
        ci95_high=round(boot.native_ci_high, 4) if boot.native_ci_high is not None else None,
        wins=boot.wins,
        losses=boot.losses,
        ties=boot.ties,
        bootstrap=boot,
        claim=claim,
    )


def _protocol_b_pooled_references(report: Path) -> dict[tuple[str, str, str, str], tuple[int, float]]:
    """Read only the two hourly pooled columns of the inventory-pinned Wave 5 table."""
    lines = report.read_text(encoding="utf-8").splitlines()
    headers = [i for i, line in enumerate(lines) if line.startswith("| Protocol B (")]
    if len(headers) != 1:
        raise ValueError("Expected one Protocol B table")
    header = [cell.strip() for cell in lines[headers[0]].split("|")]
    columns = {
        "Hourly_HRRR_Base": header.index("`Hourly_HRRR_Base` (Eq / Pool)"),
        "Hourly_HRRR_GOES": header.index("`Hourly_HRRR + GOES` (Eq / Pool)"),
    }
    subsets = {"All": "all_episodes", "Coastal": "coastal_lt35km"}
    refs = {}
    for i in range(headers[0] + 2, len(lines)):
        if not lines[i].startswith("|"):
            break
        cells = [c.strip(" *").replace("`", "") for c in lines[i].split("|")]
        product, learner = cells[1].lower().split()
        subset = subsets[cells[2].split()[0]]
        for arm, column in columns.items():
            key = (product, learner, subset, arm)
            match = re.fullmatch(r"\d+\.\d{3} / (\d+\.\d{3})", cells[column])
            if match is None or key in refs:
                raise ValueError(f"Malformed or duplicate Protocol B pooled RMSE at line {i + 1}")
            refs[key] = (i + 1, float(match[1]))
    if len(refs) != 16:
        raise ValueError("Incomplete Protocol B pooled RMSE table")
    return refs


def _protocol_b_pooled_discrepancies(
    report: Path, results_json: dict[str, Any], comparisons: list[E2ArmComparisonResult],
) -> list[DiscrepancyRecord]:
    """Bind each prose cell once to its own pooled candidate, never the primary equal-episode claim."""
    refs = _protocol_b_pooled_references(report)
    arms = {
        "hourly_hrrr_vs_daily_gridmet": "Hourly_HRRR_Base",
        "hrrr_plus_goes_vs_hrrr_base": "Hourly_HRRR_GOES",
    }
    records = []
    for item in comparisons:
        if item.aggregation != "pooled" or item.is_placebo:
            continue
        arm = arms[item.comparison]
        product, learner, subset = item.hrrr_product, item.learner, item.subset
        key = (product, learner, subset, arm)
        if key not in refs:
            raise ValueError(f"No unique Protocol B pooled reference for {key}")
        line, prose = refs.pop(key)
        block = results_json["by_hrrr_product"][product]["protocol_b_forward_25km"][learner]
        group = "all" if subset == "all_episodes" else subset
        archived = block["subsets"][group]["arms"][arm]["rmse"]
        if item.candidate_rmse is None or item.candidate_rmse != archived:
            raise ValueError(f"Protocol B pooled arm and contrast disagree for {key}")
        # Combined half-unit rounding at three prose and four JSON decimal places.
        if abs(archived - prose) <= 0.00055:
            continue
        # Preserve the existing f00 HGBR all-episode HRRR discrepancy identifier.
        suffix = "-coastal" if subset == "coastal_lt35km" else ""
        if arm == "Hourly_HRRR_GOES":
            suffix += "-goes"
        records.append(DiscrepancyRecord(
            discrepancy_id=f"e2-protob-{product}-{learner}{suffix}-pooled-rmse",
            claim_id=item.claim.claim_id,
            historical_reference=f"{prose:.3f} pp ({report.name} line {line}, {arm})",
            recomputed_value=f"{archived:.4f} pp (archived results.json, {arm})",
            first_divergent_stage="archived_results_json",
            notes="Unexplained pooled RMSE shift. Protocol B row predictions are absent from the archive.",
        ))
    if refs:
        raise ValueError(f"Missing Protocol B pooled comparisons for {sorted(refs)}")
    return records


def _extract_protocol_b_comparisons(
    results_json: dict[str, Any],
    protocol_b_audit: E2ProtocolBAudit,
    *,
    exclusions: dict[str, str],
    required_checks: dict[str, CheckStatus],
    seed: int,
) -> tuple[list[E2ArmComparisonResult], list[E2ArmComparisonResult]]:
    """Extract Protocol B (prior-year + 25 km buffer) comparisons from archived results.json at L1_INTEGRITY."""
    comps: list[E2ArmComparisonResult] = []
    placebos: list[E2ArmComparisonResult] = []

    truth_hash_all = sha256_canonical({"protocol": "B", "episodes": protocol_b_audit.target_episodes_all})
    truth_hash_cst = sha256_canonical({"protocol": "B", "episodes": protocol_b_audit.target_episodes_coastal})

    subset_map: dict[SubsetName, tuple[str, tuple[str, ...], str]] = {
        "all_episodes": ("all", tuple(protocol_b_audit.target_episodes_all), truth_hash_all),
        "coastal_lt35km": ("coastal_lt35km", tuple(protocol_b_audit.target_episodes_coastal), truth_hash_cst),
    }

    for prod in ("f00", "f01"):
        prod_block = results_json.get("by_hrrr_product", {}).get(prod, {}).get("protocol_b_forward_25km", {})
        for learner in ("hgbr", "ridge"):
            l_block = prod_block.get(learner, {})
            if not l_block:
                continue
            for subset_key, (json_sub, ep_ids, thash) in subset_map.items():
                sub_arms = l_block.get("subsets", {}).get(json_sub, {})
                n_hours = int(sub_arms.get("n_hours", 0))

                contrast_defs: list[tuple[ComparisonKind, str, bool]] = [
                    ("hourly_hrrr_vs_daily_gridmet", "Hourly_HRRR_Base_vs_Daily_Base", False),
                    ("hrrr_plus_goes_vs_hrrr_base", "Hourly_HRRR_GOES_vs_Hourly_HRRR_Base", False),
                    ("hrrr_plus_goes_vs_wholeday_placebo", "Hourly_HRRR_GOES_vs_Hourly_HRRR_ShufWD", True),
                ]
                for comp_kind, json_cname, is_placebo in contrast_defs:
                    c_data = l_block.get("contrasts", {}).get(json_cname, {}).get(json_sub, {})
                    if not c_data:
                        continue
                    for agg in ("equal_episode", "pooled"):
                        contract = build_e2_contract(
                            protocol="protocol_b_forward_25km_n8",
                            subset=subset_key,
                            hrrr_product=prod,  # type: ignore[arg-type]
                            learner=learner,  # type: ignore[arg-type]
                            aggregation=agg,  # type: ignore[arg-type]
                            comparison=comp_kind,
                            episode_ids=ep_ids,
                            truth_hash=thash,
                            exclusions=exclusions,
                            candidate_features={"source": "results.json_historical_summary", "contrast": json_cname},
                            seed=seed,
                        )
                        if agg == "equal_episode":
                            cand_v = c_data.get("rmse_model_equal_cluster")
                            base_v = c_data.get("rmse_base_equal_cluster")
                            delta_v = c_data.get("delta_rmse_equal_cluster")
                            ci = c_data.get("ci95_delta_rmse_equal_cluster") or [None, None]
                        else:
                            cand_v = c_data.get("rmse_model_pooled")
                            base_v = c_data.get("rmse_base_pooled")
                            delta_v = c_data.get("delta_rmse_pooled")
                            ci = c_data.get("ci95_delta_rmse_pooled") or [None, None]

                        ci_lo = float(ci[0]) if ci[0] is not None else None
                        ci_hi = float(ci[1]) if ci[1] is not None else None
                        # Orient improvement positive (lower RMSE is better -> negate delta and flip CI)
                        oriented_eff = -float(delta_v) if delta_v is not None else None
                        oriented_lo = -ci_hi if ci_hi is not None else None
                        oriented_hi = -ci_lo if ci_lo is not None else None
                        rel_pct = (
                            round(100.0 * (-float(delta_v)) / float(base_v), 3)
                            if (delta_v is not None and base_v)
                            else None
                        )
                        n_cl = int(c_data.get("n_clusters", len(ep_ids)))
                        n_imp = c_data.get("n_improved")
                        wins = int(n_imp) if n_imp is not None else None
                        losses = (n_cl - wins) if wins is not None else None

                        # Protocol B row-level predictions are not separately archived -> cap at L1_INTEGRITY
                        # historical summary (Plan v4 Sec 2/4/8: results.json alone cannot support a skill verdict).
                        claim = evaluate_claim_decision(
                            claim_id=contract.contract_id,
                            required_checks=required_checks,
                            has_observed_truth=True,
                            missing_evidence_reasons=[
                                "protocol_b_row_level_predictions_not_archived_L1_summary_only",
                            ],
                            oriented_effect=oriented_eff,
                            ci_low=oriented_lo,
                            ci_high=oriented_hi,
                            primary_rule="directional",
                            decision_threshold=0.0,
                            n_independent_units=n_cl,
                            min_independent_units=contract.inference.minimum_independent_units,
                            is_exploratory=True,
                        )
                        item = E2ArmComparisonResult(
                            comparison_id=contract.contract_id,
                            protocol="protocol_b_forward_25km_n8",
                            subset=subset_key,
                            hrrr_product=prod,  # type: ignore[arg-type]
                            learner=learner,  # type: ignore[arg-type]
                            aggregation=agg,  # type: ignore[arg-type]
                            comparison=comp_kind,
                            is_placebo=is_placebo,
                            evidence_level=EvidenceLevel.L1_INTEGRITY,
                            contract=contract,
                            contract_sha256=contract.sha256(),
                            n_episodes=n_cl,
                            n_hours=n_hours,
                            candidate_rmse=round(float(cand_v), 4) if cand_v is not None else None,
                            baseline_rmse=round(float(base_v), 4) if base_v is not None else None,
                            delta_rmse=round(float(delta_v), 4) if delta_v is not None else None,
                            relative_reduction_pct=rel_pct,
                            ci95_low=round(ci_lo, 4) if ci_lo is not None else None,
                            ci95_high=round(ci_hi, 4) if ci_hi is not None else None,
                            wins=wins,
                            losses=losses,
                            ties=0 if wins is not None else None,
                            bootstrap=None,
                            claim=claim,
                            historical_reference_note=(
                                "Attributed historical summary from archived results.json (L1_INTEGRITY); "
                                "Protocol B fold chronology and 25 km station buffer verified directly on dataset.csv.gz."
                            ),
                        )
                        if is_placebo:
                            placebos.append(item)
                        else:
                            comps.append(item)

    return comps, placebos


def run_e2_dfmc(
    archive_root: str | Path,
    *,
    n_bootstrap: int = 1000,
    seed: int = 20261213,
    run_placebo_continuity_audit: bool = True,
) -> E2StudyReport:
    """Run the offline M1 audit for Study E2 across Protocol A (L2) and Protocol B (L1 + split audit)."""
    paths = _resolve_e2_paths(Path(archive_root))
    loeo_df = pd.read_csv(paths["loeo_preds"])
    dataset_df = pd.read_csv(
        paths["w2_dataset"],
        usecols=[
            "episode_id",
            "station_id",
            "time_utc",
            "lat",
            "lon",
            "dist_coast_km",
            "dfmc_10h_pct",
            "wind_ms",
            "lf_canopy_height_m",
            "lf_ch_raw_unscaled",
        ],
    )
    results_json = json.loads(paths["results_json"].read_text(encoding="utf-8"))

    truth = _protocol_a_truth(dataset_df)
    if not _protocol_a_truth(loeo_df).equals(truth):
        raise ValueError("E2 LOEO station-hour observations diverged from the source dataset.")
    reconciliation = reconcile_e2_stations_and_qc(
        archive_root,
        loeo_df=loeo_df,
        dataset_df=dataset_df,
    )

    # Source clock checks separating f00 analysis vs f01 forecast vs 1-day-lagged GridMET
    sample_cutoff = datetime(2025, 1, 8, 12, 0, tzinfo=UTC)
    clock_checks = {
        "hrrr_f00_analysis": check_source_clock(
            SourceClockRecord(
                source_name="hrrr_f00_analysis",
                is_forecast=False,
                valid_time=datetime(2025, 1, 8, 12, 0, tzinfo=UTC),
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                declared_latency_minutes=45.0,
                retrieval_evidence="aws_open_data_hrrrzarr_archive",
            ),
            cutoff_time=sample_cutoff,
            require_operational=False,
        ),
        "hrrr_f01_forecast": check_source_clock(
            SourceClockRecord(
                source_name="hrrr_f01_forecast",
                is_forecast=True,
                issue_time=datetime(2025, 1, 8, 11, 0, tzinfo=UTC),
                valid_time=datetime(2025, 1, 8, 12, 0, tzinfo=UTC),
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                declared_latency_minutes=45.0,
                retrieval_evidence="aws_open_data_noaa_hrrr_grib2_archive",
            ),
            cutoff_time=sample_cutoff,
            require_operational=False,
        ),
        "gridmet_1d_lag": check_source_clock(
            SourceClockRecord(
                source_name="gridmet_1d_lag",
                is_forecast=False,
                valid_time=datetime(2025, 1, 7, 0, 0, tzinfo=UTC),
                publication_time=datetime(2025, 1, 8, 6, 0, tzinfo=UTC),
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                retrieval_evidence="gridmet_causal_previous_day_lag",
            ),
            cutoff_time=sample_cutoff,
            require_operational=True,
        ),
    }

    placebo_audit = (
        _run_placebo_continuity_sample(paths["w2_goes_grid"], dataset_df, seed=101)
        if run_placebo_continuity_audit
        else None
    )

    protocol_b_audit = _audit_protocol_b_splits(dataset_df, buffer_km=25.0, min_target_year=2021)

    exclusions = {
        "BVRC1": "excluded_unphysical_dry_1h_step_jump_23pct_at_RH_lt_50pct",
        "PPEC1": "flagged_stuck_zero_anemometer_sensitivity_reported",
    }

    # Build CheckResults for the E2 ApplicabilityMatrix
    sensor_qc_ok = (
        reconciliation.bvrc1_excluded_in_archive
        and reconciliation.all_timestamps_utc
        and reconciliation.n_duplicate_station_timestamps == 0
        and reconciliation.landfire_ch_check.status == CheckStatus.PASS
    )
    if placebo_audit is None:
        placebo_status = CheckStatus.NOT_RUN
        placebo_reason = (
            "Whole-day placebo grid unavailable." if run_placebo_continuity_audit
            else "Whole-day placebo continuity audit skipped."
        )
    else:
        placebo_status = CheckStatus.PASS if placebo_audit.passed else CheckStatus.FAIL
        placebo_reason = (
            f"Whole-day shuffle continuity verified on sampled trajectories (step ratio={placebo_audit.step_ratio})."
            if placebo_audit.passed else "Whole-day shuffle continuity check failed."
        )
    split_ok = protocol_b_audit.chronology_audit.passed and protocol_b_audit.all_folds_buffer_pass

    check_results = [
        CheckResult(
            check_id="g1_inputs_sensor_qc_and_rights",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS if sensor_qc_ok else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                "Station IDs, UTC timestamps, LANDFIRE CH/10 scaling, and BVRC1/PPEC1 QC reconciled."
                if sensor_qc_ok
                else "Station reconciliation or LANDFIRE scaling check failed."
            ),
            details={
                "bvrc1_excluded": reconciliation.bvrc1_excluded_in_archive,
                "ppec1_stuck_zero_wind": reconciliation.ppec1_stuck_zero_wind_detected,
                "duplicates": reconciliation.n_duplicate_station_timestamps,
            },
        ),
        CheckResult(
            check_id="g2_physics_spread_symmetry",
            family=CheckFamily.G2_PHYSICS,
            status=CheckStatus.NOT_APPLICABLE,
            severity=CheckSeverity.DIAGNOSTIC,
            reason="Point-station DFMC forecasting does not run 2D spread grid stencils.",
        ),
        CheckResult(
            check_id="g3_availability_forecast_vs_obs_clock",
            family=CheckFamily.G3_AVAILABILITY,
            status=CheckStatus.PASS
            if (clock_checks["hrrr_f01_forecast"].passed and clock_checks["gridmet_1d_lag"].passed)
            else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                "Strictly causal f01 forecast (init t-1h + 45m latency <= cutoff) and lagged GridMET pass; "
                "f00 analysis availability flagged separately as delayed analysis."
            ),
            details={k: v.passed for k, v in clock_checks.items()},
        ),
        CheckResult(
            check_id="g4_leakage_split_and_buffer",
            family=CheckFamily.G4_LEAKAGE,
            status=CheckStatus.PASS if split_ok else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Protocol B chronology and >=25 km spatial buffer verified across "
                f"{protocol_b_audit.n_target_episodes_all} target episodes "
                f"(min observed={protocol_b_audit.min_observed_buffer_km} km)."
                if split_ok
                else "Protocol B chronology or 25 km spatial buffer violation detected."
            ),
        ),
        CheckResult(
            check_id="g5_comparison_protocol_and_baseline",
            family=CheckFamily.G5_COMPARISON,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=(
                "Protocol A station-hours, episode IDs, targets and coast distances match the source. "
                "Station IDs are disjoint across episodes. Protocol B uses separate summary contracts."
            ),
        ),
        CheckResult(
            check_id="g6_interpretation_whole_day_placebo",
            family=CheckFamily.G6_INTERPRETATION,
            status=placebo_status,
            severity=CheckSeverity.REQUIRED,
            reason=placebo_reason,
        ),
    ]

    matrix = default_applicability_matrix("e2_dfmc")
    applicability = matrix.evaluate(check_results)
    required_status_map = {
        cr.check_id: cr.status
        for cr in check_results
        if cr.status != CheckStatus.NOT_APPLICABLE
    }

    comparisons: list[E2ArmComparisonResult] = []
    placebo_comparisons: list[E2ArmComparisonResult] = []

    # Protocol A (15-episode LOEO) recomputed directly from loeo_predictions_hourly_hrrr.csv.gz at L2
    subsets_a: dict[SubsetName, pd.DataFrame] = {
        "all_episodes": loeo_df,
        "coastal_lt35km": loeo_df[loeo_df["dist_coast_km"] < 35.0].reset_index(drop=True),
    }
    for subset_key, sub_df in subsets_a.items():
        subset_truth = truth if subset_key == "all_episodes" else truth[truth["dist_coast_km"] < 35.0]
        truth_hash = _protocol_a_truth_hash(subset_truth)
        for prod in ("f00", "f01"):
            for learner in ("hgbr", "ridge"):
                daily_col = f"daily_{learner}_base"
                hrrr_base_col = f"hrrr_{prod}_{learner}_base"
                hrrr_goes_col = f"hrrr_{prod}_{learner}_goes"
                shuf_col = f"hrrr_{prod}_{learner}_shuf_wd101"

                for agg in ("equal_episode", "pooled"):
                    # Comparison 1: Hourly HRRR vs 1-day-lagged GridMET
                    comparisons.append(
                        _evaluate_protocol_a_comparison(
                            sub_df,
                            subset=subset_key,
                            truth_hash=truth_hash,
                            hrrr_product=prod,  # type: ignore[arg-type]
                            learner=learner,  # type: ignore[arg-type]
                            aggregation=agg,  # type: ignore[arg-type]
                            comparison="hourly_hrrr_vs_daily_gridmet",
                            cand_col=hrrr_base_col,
                            base_col=daily_col,
                            exclusions=exclusions,
                            required_checks=required_status_map,
                            n_bootstrap=n_bootstrap,
                            seed=seed,
                        )
                    )
                    # Comparison 2: Hourly HRRR + GOES vs matched Hourly HRRR baseline
                    comparisons.append(
                        _evaluate_protocol_a_comparison(
                            sub_df,
                            subset=subset_key,
                            truth_hash=truth_hash,
                            hrrr_product=prod,  # type: ignore[arg-type]
                            learner=learner,  # type: ignore[arg-type]
                            aggregation=agg,  # type: ignore[arg-type]
                            comparison="hrrr_plus_goes_vs_hrrr_base",
                            cand_col=hrrr_goes_col,
                            base_col=hrrr_base_col,
                            exclusions=exclusions,
                            required_checks=required_status_map,
                            n_bootstrap=n_bootstrap,
                            seed=seed,
                        )
                    )
                    # Separate Placebo Comparison: Hourly HRRR + GOES vs Whole-Day Shuffle Placebo
                    placebo_comparisons.append(
                        _evaluate_protocol_a_comparison(
                            sub_df,
                            subset=subset_key,
                            truth_hash=truth_hash,
                            hrrr_product=prod,  # type: ignore[arg-type]
                            learner=learner,  # type: ignore[arg-type]
                            aggregation=agg,  # type: ignore[arg-type]
                            comparison="hrrr_plus_goes_vs_wholeday_placebo",
                            cand_col=hrrr_goes_col,
                            base_col=shuf_col,
                            exclusions=exclusions,
                            required_checks=required_status_map,
                            n_bootstrap=n_bootstrap,
                            seed=seed,
                        )
                    )

    # Protocol B (prior years + 25 km buffer, 2021-2025)
    pb_comps, pb_placebos = _extract_protocol_b_comparisons(
        results_json,
        protocol_b_audit,
        exclusions=exclusions,
        required_checks=required_status_map,
        seed=seed,
    )
    records = _protocol_b_pooled_discrepancies(
        Path(archive_root).expanduser() / PROTOCOL_B_REPORT, results_json, pb_comps,
    )
    protocol_b_audit = protocol_b_audit.model_copy(update={
        "pooled_discrepancies": records,
        "discrepancy_notes": [
            f"{d.claim_id} pooled RMSE {d.recomputed_value} vs {d.historical_reference}" for d in records
        ],
    })
    comparisons.extend(pb_comps)
    placebo_comparisons.extend(pb_placebos)

    return E2StudyReport(
        reconciliation=reconciliation,
        clock_checks=clock_checks,
        placebo_continuity_audit=placebo_audit,
        protocol_b_audit=protocol_b_audit,
        comparisons=comparisons,
        placebo_comparisons=placebo_comparisons,
        applicability=applicability,
        check_results=check_results,
    )


def check_e2_claim_is_not_false_equivalence(item: E2ArmComparisonResult) -> bool:
    """Verify a zero-crossing CI never produces PRACTICALLY_EQUIVALENT without an equivalence rule."""
    if item.ci95_low is not None and item.ci95_high is not None:
        crosses_zero = item.ci95_low <= 0.0 <= item.ci95_high
        if crosses_zero and item.claim.state == ClaimState.PRACTICALLY_EQUIVALENT:
            return False
    return True
