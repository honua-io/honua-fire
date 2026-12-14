"""Within-fire neighborhood & building-level adaptive triage discovery study.

Tests the primary open scientific direction identified after the hindsight ceiling
diagnostic: adapting *within* individual fires—down to neighborhoods and buildings—
as delayed, noisy local inspection reports and partial sensor updates arrive.

Compares four matched strategies on identical frozen multi-panel rosters, identical
10-batch delayed noisy feedback (80% sensitivity / 98% specificity, 1-batch delay),
and identical review budgets:
1. ``static_prior_only`` — initial sensor prior, ignores field reports.
2. ``pooled_global_feedback`` — fixed global smoothing radius & fixed prior blend.
3. ``nearest_neighbor_local`` — simple strong local nearest-neighbor search control.
4. ``adaptive_neighborhood_partial_pool`` — per-building partial pooling: adapts
   each building's smoothing bandwidth to its local neighborhood spacing and smoothly
   shifts weight from sensor prior to returned local evidence per building based on
   local report support density and sensor availability.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from honua_fire.discovery.failure_analysis import (
    AutomatedFailureReport,
    run_automated_failure_analysis,
)
from honua_fire.discovery.info_value import (
    BottleneckDiagnosis,
    diagnose_primary_bottleneck,
    evaluate_lever_gain,
)
from honua_fire.discovery.native_replay import (
    NativeExperimentSpec,
    NativeReplayVerification,
    run_and_package_native_experiment,
    verify_and_replay_native_bundle,
)
from honua_fire.discovery.regime import (
    characterize_cohort_regimes,
    summarize_regime_distribution,
)

ADAPTIVE_ARMS: tuple[str, ...] = (
    "static_prior_only",
    "pooled_global_feedback",
    "nearest_neighbor_local",
    "adaptive_neighborhood_partial_pool",
)


def _sim_noisy_report(event_id: str, site_id: str, outcome: int) -> int:
    digest = hashlib.sha256(f"{event_id}|{site_id}|within_fire_report".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return (1 if u < 0.80 else 0) if outcome == 1 else (0 if u < 0.98 else 1)


def _generate_mixed_neighborhood_event(
    rng: np.random.Generator,
    *,
    panel_id: str,
    block_id: str,
    event_id: str,
    base_utc: datetime,
    n_urban_pockets: int = 2,
    sites_per_pocket: int = 35,
    n_forest_sites: int = 40,
) -> list[dict[str, Any]]:
    """Generate one mixed-regime fire with dense urban pockets + sparse forest + outage zone."""
    rows: list[dict[str, Any]] = []
    idx = 0

    # Dense urban pockets: one burned pocket with missing/stale optical sensor, one intact.
    for p_idx in range(n_urban_pockets):
        cx = 0.22 + 0.56 * p_idx + float(rng.uniform(-0.04, 0.04))
        cy = float(rng.uniform(0.22, 0.78))
        is_burned_pocket = p_idx == 0
        xs = np.clip(rng.normal(cx, 0.045, size=sites_per_pocket), 0.01, 0.99)
        ys = np.clip(rng.normal(cy, 0.045, size=sites_per_pocket), 0.01, 0.99)
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        p_dest = (
            np.clip(0.88 * np.exp(-d2 / 0.008) + 0.05, 0.05, 0.95)
            if is_burned_pocket
            else np.clip(0.06 * np.exp(-d2 / 0.008) + 0.02, 0.01, 0.12)
        )
        y_dest = (rng.uniform(size=sites_per_pocket) < p_dest).astype(int)
        # Simulate early smoke/cloud outage masking part of the burned urban pocket.
        has_sensor = rng.uniform(size=sites_per_pocket) > (0.55 if is_burned_pocket else 0.15)
        raw_prior = np.clip(
            (0.62 if is_burned_pocket else 0.35) + rng.normal(0.0, 0.20, size=sites_per_pocket),
            0.0,
            1.0,
        )
        for i in range(sites_per_pocket):
            rows.append(
                {
                    "panel_id": panel_id,
                    "block_id": block_id,
                    "event_id": event_id,
                    "site_id": f"{event_id}_s{idx:03d}",
                    "x": round(float(xs[i]), 6),
                    "y": round(float(ys[i]), 6),
                    "landscape_class": "urban",
                    "building_density_per_km2": round(float(rng.uniform(450.0, 900.0)), 2),
                    "edge_gap_m": round(float(rng.uniform(4.0, 14.0)), 2),
                    "canopy_cover_pct": round(float(rng.uniform(5.0, 22.0)), 2),
                    "slope_deg": round(float(rng.uniform(1.0, 8.0)), 2),
                    "vpd_kpa": round(float(rng.uniform(2.5, 4.5)), 2),
                    "has_usable_optical": bool(has_sensor[i]),
                    "has_viirs_thermal": bool(rng.uniform() > 0.15),
                    "sensor_prior": round(float(raw_prior[i]), 6) if has_sensor[i] else -1.0,
                    "sealed_outcome": int(y_dest[i]),
                    "ignition_utc": base_utc.isoformat(),
                }
            )
            idx += 1

    # Sparse forest/WUI zone: broader spatial correlation, informative thermal/optical prior.
    fx, fy = float(rng.uniform(0.35, 0.65)), float(rng.uniform(0.25, 0.75))
    xs_f = rng.uniform(0.02, 0.98, size=n_forest_sites)
    ys_f = rng.uniform(0.02, 0.98, size=n_forest_sites)
    d2_f = (xs_f - fx) ** 2 + (ys_f - fy) ** 2
    p_f = np.clip(0.04 + 0.75 * np.exp(-d2_f / 0.055), 0.02, 0.85)
    y_f = (rng.uniform(size=n_forest_sites) < p_f).astype(int)
    prior_f = np.clip(0.85 * np.exp(-d2_f / 0.06) + rng.normal(0.0, 0.12, size=n_forest_sites), 0.0, 1.0)
    for i in range(n_forest_sites):
        tag = "unknown" if (i % 10 == 0) else "forest"
        rows.append(
            {
                "panel_id": panel_id,
                "block_id": block_id,
                "event_id": event_id,
                "site_id": f"{event_id}_s{idx:03d}",
                "x": round(float(xs_f[i]), 6),
                "y": round(float(ys_f[i]), 6),
                "landscape_class": tag,
                "building_density_per_km2": round(float(rng.uniform(15.0, 80.0)), 2),
                "edge_gap_m": round(float(rng.uniform(25.0, 60.0)), 2),
                "canopy_cover_pct": round(float(rng.uniform(45.0, 85.0)), 2),
                "slope_deg": round(float(rng.uniform(10.0, 28.0)), 2),
                "vpd_kpa": round(float(rng.uniform(2.0, 4.0)), 2),
                "has_usable_optical": True,
                "has_viirs_thermal": True,
                "sensor_prior": round(float(prior_f[i]), 6),
                "sealed_outcome": int(y_f[i]),
                "ignition_utc": base_utc.isoformat(),
            }
        )
        idx += 1
    return rows


def build_within_fire_mixed_regime_inputs(
    *,
    n_blocks_per_panel: int = 12,
    seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Build deterministic frozen multi-panel mixed-regime rosters for adaptive triage."""
    rng = np.random.default_rng(seed)
    panels = (
        ("california_mixed_sim", datetime(2024, 9, 1, tzinfo=UTC)),
        ("west_mixed_sim", datetime(2023, 8, 1, tzinfo=UTC)),
    )
    rows: list[dict[str, Any]] = []
    for panel_id, base_dt in panels:
        for b_idx in range(n_blocks_per_panel):
            rows.extend(
                _generate_mixed_neighborhood_event(
                    rng,
                    panel_id=panel_id,
                    block_id=f"{panel_id}_blk_{b_idx:02d}",
                    event_id=f"{panel_id}_evt_{b_idx:02d}",
                    base_utc=base_dt + timedelta(days=b_idx * 4),
                )
            )
    return rows


def _local_spacing_bandwidth(xs: np.ndarray, ys: np.ndarray, k: int = 6) -> np.ndarray:
    """Compute each building's local neighborhood spacing scale (k-NN distance)."""
    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    dists = np.sqrt(dx * dx + dy * dy)
    k_eff = min(k, len(xs) - 1)
    sorted_d = np.partition(dists, k_eff, axis=1)[:, 1 : k_eff + 1]
    return np.clip(np.median(sorted_d, axis=1), 0.025, 0.22)


def _score_arm_batch(
    *,
    arm: str,
    xs: np.ndarray,
    ys: np.ndarray,
    priors: np.ndarray,
    has_prior: np.ndarray,
    local_bw: np.ndarray,
    remaining: np.ndarray,
    available_reports: list[tuple[int, int]],
) -> np.ndarray:
    valid_prior = np.where(has_prior[remaining], priors[remaining], 0.30)
    if arm == "static_prior_only" or not available_reports:
        if arm == "nearest_neighbor_local" and not available_reports:
            # Neutral spatial exploration prior before any reports return.
            return np.where(has_prior[remaining], 0.25 * priors[remaining], 0.20)
        return valid_prior

    rep_idx = np.array([i for i, _ in available_reports], dtype=int)
    rep_val = np.array([v for _, v in available_reports], dtype=float)
    dx = xs[remaining][:, None] - xs[rep_idx][None, :]
    dy = ys[remaining][:, None] - ys[rep_idx][None, :]
    dist2 = dx * dx + dy * dy

    if arm == "pooled_global_feedback":
        # Fixed wide global kernel ignores urban vs forest spacing and sensor outages.
        w = np.exp(-dist2 / (2.0 * 0.20 * 0.20))
        local_est = (w @ rep_val + 0.30) / (w.sum(axis=1) + 1.0)
        return 0.50 * valid_prior + 0.50 * local_est

    if arm == "nearest_neighbor_local":
        # Pure nearest-neighbor distance-weighted vote (ignores sensor prior once reports exist).
        nearest = np.argmin(dist2, axis=1)
        nearest_d = np.sqrt(dist2[np.arange(len(remaining)), nearest])
        return rep_val[nearest] * np.exp(-nearest_d / 0.15) + 0.05 * valid_prior

    # adaptive_neighborhood_partial_pool:
    # Per-building adaptive bandwidth + support-gated partial pooling + outage fallback.
    bw = local_bw[remaining][:, None]
    w = np.exp(-dist2 / (2.0 * bw * bw))
    support = w.sum(axis=1)
    local_est = (w @ rep_val + 0.20 * valid_prior) / (support + 0.20)
    # Buildings with dense returned local reports lean on local evidence; buildings in
    # unscouted areas lean on valid sensor prior (or conservative uncertainty under outage).
    prior_strength = np.where(has_prior[remaining], 0.65, 0.12)
    alpha_local = support / (support + prior_strength)
    outage_bonus = np.where((~has_prior[remaining]) & (support > 0.25), 0.10 * local_est, 0.0)
    return (1.0 - alpha_local) * valid_prior + alpha_local * local_est + outage_bonus


def run_within_fire_adaptive_policy(
    inputs: Sequence[dict[str, Any]],
    spec: NativeExperimentSpec,
) -> pd.DataFrame:
    """Registered native runner for the within-fire neighborhood adaptive triage study."""
    df = pd.DataFrame(inputs)
    all_arms = (spec.candidate_arm, *spec.comparator_arms)
    actions: list[dict[str, Any]] = []

    for (_, _, _), ev_df in df.groupby(["panel_id", "block_id", "event_id"], sort=True):
        ev = ev_df.sort_values("site_id").reset_index(drop=True)
        xs = ev["x"].to_numpy(dtype=float)
        ys = ev["y"].to_numpy(dtype=float)
        priors = ev["sensor_prior"].to_numpy(dtype=float)
        has_prior = ev["has_usable_optical"].astype(bool).to_numpy() & (priors >= 0.0)
        outcomes = ev["sealed_outcome"].to_numpy(dtype=int)
        site_ids = ev["site_id"].astype(str).tolist()
        local_bw = _local_spacing_bandwidth(xs, ys)
        panel_id = str(ev["panel_id"].iloc[0])
        block_id = str(ev["block_id"].iloc[0])
        event_id = str(ev["event_id"].iloc[0])
        base_utc = datetime.fromisoformat(str(ev["ignition_utc"].iloc[0]))

        for arm in all_arms:
            actions.extend(
                _simulate_single_adaptive_arm(
                    arm=arm,
                    spec=spec,
                    panel_id=panel_id,
                    block_id=block_id,
                    event_id=event_id,
                    base_utc=base_utc,
                    xs=xs,
                    ys=ys,
                    priors=priors,
                    has_prior=has_prior,
                    local_bw=local_bw,
                    outcomes=outcomes,
                    site_ids=site_ids,
                )
            )
    return pd.DataFrame(actions)


def _simulate_single_adaptive_arm(
    *,
    arm: str,
    spec: NativeExperimentSpec,
    panel_id: str,
    block_id: str,
    event_id: str,
    base_utc: datetime,
    xs: np.ndarray,
    ys: np.ndarray,
    priors: np.ndarray,
    has_prior: np.ndarray,
    local_bw: np.ndarray,
    outcomes: np.ndarray,
    site_ids: list[str],
) -> list[dict[str, Any]]:
    n_sites = len(site_ids)
    total_budget = min(spec.budget_slots, n_sites)
    per_batch = max(1, total_budget // spec.n_batches)
    selected = np.zeros(n_sites, dtype=bool)
    scheduled: list[tuple[int, int, int]] = []
    out: list[dict[str, Any]] = []
    slot_idx = 0

    for batch_idx in range(spec.n_batches):
        if slot_idx >= total_budget:
            break
        remaining = np.flatnonzero(~selected)
        avail = [(i, v) for avail_b, i, v in scheduled if avail_b <= batch_idx]
        scores = _score_arm_batch(
            arm=arm,
            xs=xs,
            ys=ys,
            priors=priors,
            has_prior=has_prior,
            local_bw=local_bw,
            remaining=remaining,
            available_reports=avail,
        )
        take = min(per_batch, total_budget - slot_idx, len(remaining))
        order = sorted(
            range(len(remaining)),
            key=lambda pos: (-round(float(scores[pos]), 9), site_ids[remaining[pos]]),
        )[:take]
        dec_dt = base_utc + timedelta(days=3, hours=batch_idx * 6)
        avail_batch = batch_idx + spec.feedback_delay_batches + 1
        for pos in order:
            site_i = int(remaining[pos])
            selected[site_i] = True
            noisy = _sim_noisy_report(event_id, site_ids[site_i], int(outcomes[site_i]))
            scheduled.append((avail_batch, site_i, noisy))
            out.append(
                {
                    "panel_id": panel_id,
                    "block_id": block_id,
                    "event_id": event_id,
                    "arm": arm,
                    "batch_idx": batch_idx,
                    "slot_idx": slot_idx,
                    "site_id": site_ids[site_i],
                    "score_at_dispatch": round(float(scores[pos]), 8),
                    "reports_consumed_count": len(avail),
                    "decision_utc": dec_dt.isoformat(),
                    "report_available_batch": avail_batch,
                    "observed_report": noisy,
                    "sealed_outcome": int(outcomes[site_i]),
                }
            )
            slot_idx += 1
    return out


def default_within_fire_adaptive_spec(
    *,
    n_bootstrap: int = 1_500,
    target_margin_pp: float = 1.0,
) -> NativeExperimentSpec:
    """Build the locked NativeExperimentSpec for the within-fire adaptive triage study."""
    return NativeExperimentSpec(
        study_id="discovery.within_fire_neighborhood_adaptive.v1",
        runner_module="honua_fire.discovery.within_fire_adaptive",
        runner_callable="run_within_fire_adaptive_policy",
        candidate_arm="adaptive_neighborhood_partial_pool",
        comparator_arms=(
            "static_prior_only",
            "pooled_global_feedback",
            "nearest_neighbor_local",
        ),
        required_primary_panels=("california_mixed_sim", "west_mixed_sim"),
        min_blocks_per_panel=5,
        target_margin_pp=target_margin_pp,
        n_bootstrap=n_bootstrap,
        n_batches=10,
        budget_slots=50,
        feedback_delay_batches=1,
        feedback_provenance="simulated_delayed_reports",
    )


def run_within_fire_discovery_dossier(
    out_bundle: Path | str,
    *,
    n_blocks_per_panel: int = 12,
    fresh_process: bool = True,
    n_bootstrap: int = 1_500,
) -> dict[str, Any]:
    """Run the full Stage 3 discovery workflow: native replay + regime + info-value + failure."""
    inputs = build_within_fire_mixed_regime_inputs(n_blocks_per_panel=n_blocks_per_panel)
    spec = default_within_fire_adaptive_spec(n_bootstrap=n_bootstrap)
    bundle_path, summary, actions = run_and_package_native_experiment(spec, inputs, out_bundle)
    verification: NativeReplayVerification = verify_and_replay_native_bundle(
        bundle_path, fresh_process=fresh_process
    )

    in_df = pd.DataFrame(inputs)
    profiles = characterize_cohort_regimes(in_df, incident_col="event_id")
    regime_summary = summarize_regime_distribution(profiles)

    ev_prec = (
        actions.groupby(["panel_id", "event_id", "arm"], sort=True)["sealed_outcome"]
        .mean()
        .unstack("arm")
        * 100.0
    ).reset_index()
    prof_df = pd.DataFrame(
        [
            {
                "event_id": p.incident_id,
                "landscape_class": p.landscape_class,
                "optical_usable_share": p.optical_usable_share,
            }
            for p in profiles
        ]
    )
    merged = ev_prec.merge(prof_df, on="event_id", how="left")

    levers = [
        evaluate_lever_gain(
            lever_name="adaptive_vs_static_prior",
            category="feedback_quality",
            candidate_by_cluster=merged["adaptive_neighborhood_partial_pool"].tolist(),
            baseline_by_cluster=merged["static_prior_only"].tolist(),
            target_margin=spec.target_margin_pp,
            n_bootstrap=n_bootstrap,
        ),
        evaluate_lever_gain(
            lever_name="adaptive_vs_pooled_global",
            category="model_upgrade",
            candidate_by_cluster=merged["adaptive_neighborhood_partial_pool"].tolist(),
            baseline_by_cluster=merged["pooled_global_feedback"].tolist(),
            target_margin=spec.target_margin_pp,
            n_bootstrap=n_bootstrap,
        ),
        evaluate_lever_gain(
            lever_name="adaptive_vs_nearest_neighbor",
            category="model_upgrade",
            candidate_by_cluster=merged["adaptive_neighborhood_partial_pool"].tolist(),
            baseline_by_cluster=merged["nearest_neighbor_local"].tolist(),
            target_margin=spec.target_margin_pp,
            n_bootstrap=n_bootstrap,
        ),
    ]
    bottleneck: BottleneckDiagnosis = diagnose_primary_bottleneck(levers)
    failure_report: AutomatedFailureReport = run_automated_failure_analysis(
        merged,
        comparison_name="adaptive_neighborhood_partial_pool_vs_pooled_global_feedback",
        incident_col="event_id",
        candidate_col="adaptive_neighborhood_partial_pool",
        baseline_col="pooled_global_feedback",
        era_col="panel_id",
    )

    return {
        "bundle_path": str(bundle_path),
        "summary": summary.model_dump(mode="json"),
        "verification": verification.model_dump(mode="json"),
        "regime_summary": dict(regime_summary),
        "bottleneck_diagnosis": bottleneck.model_dump(mode="json"),
        "failure_analysis": failure_report.model_dump(mode="json"),
    }
