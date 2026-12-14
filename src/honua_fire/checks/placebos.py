"""Domain placebo and localization checks (G6 Interpretation).

Implements Plan v4 Section 3 (E2 whole-day shuffle placebo; E1/E3 +100 m spatial
shift control) and Section 4 (G6 domain placebos):
- Seeded whole-day trajectory-preserving continuous temporal shuffle that keeps
  within-day diurnal curves smooth with zero within-day donor switches and exact
  missingness preservation (preventing hourly-fallback step-jump artifacts).
- +100 m spatial-shift localization check verifying that structure-level damage
  models depend on localized structure imagery rather than perimeter-scale shortcuts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field


def _to_utc_datetime(ts: Any) -> datetime:
    if isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _derangement(n: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Return a random permutation of ``0..n-1`` with no fixed points (for ``n >= 2``)."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    if n == 2:
        return np.array([1, 0], dtype=np.int64)
    for _ in range(200):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm.astype(np.int64)
    shift = int(rng.integers(1, n))
    return np.roll(np.arange(n, dtype=np.int64), shift)


def shuffle_whole_day_trajectories_continuous(
    times_utc: Sequence[Any],
    lon_deg: float,
    values: ArrayLike,
    *,
    seed: int = 101,
    min_obs_good_donor: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Seeded whole-day trajectory-preserving continuous temporal shuffle.

    Preserves within-day diurnal smoothness and exact missingness:
      1. Computes the station's 24-hour mean diurnal template ``mu(h)`` with
         periodic interpolation across any unobserved hours.
      2. For each donor local-solar day ``d``, preserves every observed hour
         verbatim and smoothly infills only interior missing hours *within that
         single donor day* via ``mu(h) + linear_interp_anomaly(d, h)`` (never
         falling back to a third donor day mid-day).
      3. Assigns each target day ``d`` a single donor day ``donor(d) != d`` via
         a seeded derangement over local-solar calendar days.
      4. Applies the target day's exact original finite/NaN mask.

    Returns ``(shuffled_values, donor_day_idx_per_row)`` so continuity audits
    can verify zero within-day donor switches directly.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    donor_ids = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return out, donor_ids
    if len(times_utc) != n:
        raise ValueError(
            f"times_utc length ({len(times_utc)}) must match values length ({n})."
        )

    rng = np.random.default_rng(seed)
    utc_dts = [_to_utc_datetime(t) for t in times_utc]
    local_dts = [dt + timedelta(hours=float(lon_deg) / 15.0) for dt in utc_dts]
    local_days = np.array([d.strftime("%Y-%m-%d") for d in local_dts], dtype=object)
    local_hrs = np.array([int(d.hour) for d in local_dts], dtype=np.int64)

    uniq_days = sorted(set(local_days.tolist()))
    day_to_idx = {d: i for i, d in enumerate(uniq_days)}
    n_days = len(uniq_days)

    # 1. Station diurnal template mu(h) over 0..23
    mu_h = np.full(24, np.nan, dtype=np.float64)
    for h in range(24):
        vals = arr[(local_hrs == h) & np.isfinite(arr)]
        if len(vals) > 0:
            mu_h[h] = float(np.mean(vals))
    valid_h = np.isfinite(mu_h)
    if not valid_h.any():
        return out, donor_ids
    if not valid_h.all():
        vh = np.where(valid_h)[0]
        vv = mu_h[vh]
        xh_ext = np.concatenate([vh - 24, vh, vh + 24]).astype(np.float64)
        vv_ext = np.concatenate([vv, vv, vv])
        mu_h = np.interp(np.arange(24, dtype=np.float64), xh_ext, vv_ext)

    # 2. Complete smooth 24-hour trajectory per single donor day
    day_obs_count = np.zeros(n_days, dtype=np.int64)
    day_trajs = np.zeros((n_days, 24), dtype=np.float64)
    for di in range(n_days):
        d_mask = (local_days == uniq_days[di]) & np.isfinite(arr)
        day_obs_count[di] = int(np.sum(d_mask))
        raw_by_h: dict[int, float] = {}
        for idx in np.where(d_mask)[0]:
            h = int(local_hrs[idx])
            raw_by_h[h] = float(arr[idx])
        obs_h = sorted(raw_by_h)
        obs_anom = [raw_by_h[h] - mu_h[h] for h in obs_h]
        if len(obs_h) == 0:
            day_trajs[di, :] = mu_h.copy()
        elif len(obs_h) == 1:
            day_trajs[di, :] = mu_h + obs_anom[0]
        else:
            anom_full = np.interp(np.arange(24, dtype=np.float64), obs_h, obs_anom)
            day_trajs[di, :] = mu_h + anom_full
            for h, v in raw_by_h.items():
                day_trajs[di, h] = v

    # 3. Derange good donor days; map any sparse target day to a distinct good donor
    good_donors = [di for di in range(n_days) if day_obs_count[di] >= min_obs_good_donor]
    if len(good_donors) < 2:
        good_donors = [di for di in range(n_days) if day_obs_count[di] >= 1]
    if len(good_donors) < 2:
        good_donors = list(range(n_days))

    donor_map: dict[int, int] = {}
    perm_good = _derangement(len(good_donors), rng)
    for k, di in enumerate(good_donors):
        donor_map[di] = good_donors[int(perm_good[k])]
    for di in range(n_days):
        if di not in donor_map:
            cands = [g for g in good_donors if g != di]
            donor_map[di] = cands[int(rng.integers(0, len(cands)))] if cands else di

    # 4. Populate shuffled series with exact original missingness mask
    for i in range(n):
        if not math.isfinite(arr[i]):
            continue
        di = day_to_idx[local_days[i]]
        donor_di = donor_map[di]
        out[i] = float(day_trajs[donor_di, int(local_hrs[i])])
        donor_ids[i] = donor_di

    return out, donor_ids


class WholeDayShuffleContinuityAudit(BaseModel):
    """Continuity audit for whole-day trajectory-preserving temporal shuffle."""

    model_config = ConfigDict(frozen=True)

    seed: int
    n_consecutive_clear_within_day_pairs: int
    within_day_donor_switches: int
    mean_abs_1h_step_real: float | None = None
    mean_abs_1h_step_shuffled: float | None = None
    step_ratio: float | None = None
    max_step_ratio: float = 1.20
    exact_missingness_match: bool
    passed: bool
    reasons: list[str] = Field(default_factory=list)


def audit_whole_day_shuffle_continuity(
    times_utc: Sequence[Any],
    station_ids: Sequence[str],
    raw_values: ArrayLike,
    shuffled_values: ArrayLike,
    donor_ids: ArrayLike,
    *,
    local_days: Sequence[str] | None = None,
    lon_by_station: Mapping[str, float] | None = None,
    eval_mask: ArrayLike | None = None,
    seed: int = 101,
    max_step_ratio: float = 1.20,
) -> WholeDayShuffleContinuityAudit:
    """Audit consecutive 1-hour clear within-day pairs for donor switches and step-jumps.

    Catches broken hourly-fallback shuffles that inject artificial step-jumps by
    switching donor days mid-day or altering missingness masks.
    """
    raw = np.asarray(raw_values, dtype=np.float64)
    shuf = np.asarray(shuffled_values, dtype=np.float64)
    dids = np.asarray(donor_ids, dtype=np.int64)
    st = np.asarray([str(s) for s in station_ids], dtype=object)
    t = pd.to_datetime(list(times_utc), utc=True)

    n = len(raw)
    if not (len(shuf) == n and len(dids) == n and len(st) == n and len(t) == n):
        raise ValueError("All input arrays must have identical length.")

    exact_missingness = bool(np.array_equal(np.isfinite(raw), np.isfinite(shuf)))
    if n == 0:
        return WholeDayShuffleContinuityAudit(
            seed=seed,
            n_consecutive_clear_within_day_pairs=0,
            within_day_donor_switches=0,
            max_step_ratio=max_step_ratio,
            exact_missingness_match=exact_missingness,
            passed=exact_missingness,
            reasons=[] if exact_missingness else ["missingness_mask_changed"],
        )

    if local_days is not None:
        ld = np.asarray([str(d) for d in local_days], dtype=object)
    elif lon_by_station is not None:
        ld = np.asarray(
            [
                (_to_utc_datetime(ts) + timedelta(hours=float(lon_by_station[str(sid)]) / 15.0)).strftime(
                    "%Y-%m-%d"
                )
                for ts, sid in zip(t, st, strict=True)
            ],
            dtype=object,
        )
    else:
        ld = np.asarray([ts.strftime("%Y-%m-%d") for ts in t], dtype=object)

    ev = np.ones(n, dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool)
    clear = ev & np.isfinite(raw)

    dt_diff = t.diff().to_numpy()
    one_hour = np.timedelta64(1, "h")
    pairs = (
        clear
        & np.roll(clear, 1)
        & (st == np.roll(st, 1))
        & (ld == np.roll(ld, 1))
        & (dt_diff == one_hour)
    )
    pairs[0] = False

    n_pairs = int(np.sum(pairs))
    reasons: list[str] = []
    if not exact_missingness:
        reasons.append("missingness_mask_mismatch")

    if n_pairs == 0:
        return WholeDayShuffleContinuityAudit(
            seed=seed,
            n_consecutive_clear_within_day_pairs=0,
            within_day_donor_switches=0,
            max_step_ratio=max_step_ratio,
            exact_missingness_match=exact_missingness,
            passed=len(reasons) == 0,
            reasons=reasons,
        )

    switches = int(np.sum((dids != np.roll(dids, 1))[pairs]))
    step_real = float(np.mean(np.abs(raw - np.roll(raw, 1))[pairs]))
    step_shuf = float(np.mean(np.abs(shuf - np.roll(shuf, 1))[pairs]))
    step_ratio = (step_shuf / step_real) if step_real > 1e-12 else None

    if switches > 0:
        reasons.append(f"within_day_donor_switches_detected:{switches}/{n_pairs}")
    if step_ratio is not None and step_ratio > max_step_ratio:
        reasons.append(
            f"step_jump_inflation_detected:ratio={step_ratio:.3f}>{max_step_ratio:.3f}"
        )

    return WholeDayShuffleContinuityAudit(
        seed=seed,
        n_consecutive_clear_within_day_pairs=n_pairs,
        within_day_donor_switches=switches,
        mean_abs_1h_step_real=round(step_real, 4),
        mean_abs_1h_step_shuffled=round(step_shuf, 4),
        step_ratio=round(step_ratio, 4) if step_ratio is not None else None,
        max_step_ratio=max_step_ratio,
        exact_missingness_match=exact_missingness,
        passed=len(reasons) == 0,
        reasons=reasons,
    )


def _binary_auroc(y_true: NDArray[np.int_], scores: NDArray[np.float64]) -> float | None:
    """Rank-based Mann-Whitney U AUROC returning None if only one class is present."""
    ok = np.isfinite(scores)
    y = y_true[ok]
    s = scores[ok]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    # Average ranks for ties
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


class SpatialShiftLocalizationResult(BaseModel):
    """Outcome of a +100 m spatial-shift localization placebo check (E1/E3)."""

    model_config = ConfigDict(frozen=True)

    arm_name: str
    shift_meters: float = 100.0
    metric_name: str = "mean_incident_auroc"
    real_score: float
    shifted_score: float
    score_drop: float
    n_incidents: int
    n_incidents_dropped: int
    drop_fraction: float
    min_expected_drop: float = 0.05
    min_drop_fraction: float = 0.75
    real_within_100m_pair_acc: float | None = None
    shifted_within_100m_pair_acc: float | None = None
    max_shifted_pair_acc: float = 0.65
    passed: bool
    status: Literal["PASS", "FAIL"]
    reasons: list[str] = Field(default_factory=list)


def evaluate_spatial_shift_localization(
    *,
    arm_name: str,
    real_incident_scores: Mapping[str, float],
    shifted_incident_scores: Mapping[str, float],
    shift_meters: float = 100.0,
    metric_name: str = "mean_incident_auroc",
    min_expected_drop: float = 0.05,
    min_drop_fraction: float = 0.75,
    real_within_100m_pair_acc: float | None = None,
    shifted_within_100m_pair_acc: float | None = None,
    max_shifted_pair_acc: float = 0.65,
) -> SpatialShiftLocalizationResult:
    """Check that a +100 m spatial shift collapses structure-level discrimination.

    A model that truly localizes structure damage must lose substantial skill when
    its imagery is shifted by +100 m; if score remains flat under +100 m shift, the
    model is relying on perimeter-scale or non-local context rather than roof signal.
    """
    if shift_meters <= 0.0:
        raise ValueError(f"shift_meters must be positive, got {shift_meters}.")

    common = sorted(set(real_incident_scores.keys()) & set(shifted_incident_scores.keys()))
    if not common:
        raise ValueError("No overlapping incident IDs between real and shifted scores.")

    real_vals = np.array([float(real_incident_scores[k]) for k in common], dtype=np.float64)
    shuf_vals = np.array([float(shifted_incident_scores[k]) for k in common], dtype=np.float64)
    valid = np.isfinite(real_vals) & np.isfinite(shuf_vals)
    if not np.any(valid):
        raise ValueError("All paired real/shifted incident scores are non-finite.")

    rv = real_vals[valid]
    sv = shuf_vals[valid]
    drops = rv - sv
    mean_real = float(np.mean(rv))
    mean_shifted = float(np.mean(sv))
    mean_drop = float(np.mean(drops))
    n_inc = int(len(drops))
    n_dropped = int(np.sum(drops > 0.0))
    return evaluate_spatial_shift_summary(
        arm_name=arm_name,
        shift_meters=shift_meters,
        metric_name=metric_name,
        mean_real=mean_real,
        mean_shifted=mean_shifted,
        mean_drop=mean_drop,
        n_inc=n_inc,
        n_dropped=n_dropped,
        min_expected_drop=min_expected_drop,
        min_drop_fraction=min_drop_fraction,
        real_within_100m_pair_acc=real_within_100m_pair_acc,
        shifted_within_100m_pair_acc=shifted_within_100m_pair_acc,
        max_shifted_pair_acc=max_shifted_pair_acc,
    )


def evaluate_spatial_shift_summary(
    *,
    arm_name: str,
    mean_real: float,
    mean_shifted: float,
    mean_drop: float,
    n_inc: int,
    n_dropped: int,
    shift_meters: float = 100.0,
    metric_name: str = "mean_incident_auroc",
    min_expected_drop: float = 0.05,
    min_drop_fraction: float = 0.75,
    real_within_100m_pair_acc: float | None = None,
    shifted_within_100m_pair_acc: float | None = None,
    max_shifted_pair_acc: float = 0.65,
) -> SpatialShiftLocalizationResult:
    """Apply the same drop and consistency gates to observed or archived aggregates."""
    if n_inc <= 0 or not 0 <= n_dropped <= n_inc or shift_meters <= 0:
        raise ValueError("Invalid spatial-shift count or distance.")
    if not np.isfinite([mean_real, mean_shifted, mean_drop]).all():
        raise ValueError("Spatial-shift scores must be finite.")
    for accuracy in (real_within_100m_pair_acc, shifted_within_100m_pair_acc):
        if accuracy is not None and not 0 <= accuracy <= 1:
            raise ValueError("Spatial-shift pair accuracy outside [0, 1].")
    drop_frac = float(n_dropped / n_inc)

    reasons: list[str] = []
    if mean_drop < min_expected_drop:
        reasons.append(
            f"insufficient_spatial_localization_drop:{mean_drop:.4f}<{min_expected_drop:.4f}"
        )
    if drop_frac < min_drop_fraction:
        reasons.append(
            f"insufficient_incident_drop_consistency:{n_dropped}/{n_inc}<{min_drop_fraction:.2f}"
        )
    if (
        shifted_within_100m_pair_acc is not None
        and shifted_within_100m_pair_acc > max_shifted_pair_acc
    ):
        reasons.append(
            f"shifted_100m_pair_accuracy_still_high:{shifted_within_100m_pair_acc:.4f}>{max_shifted_pair_acc:.4f}"
        )

    passed = len(reasons) == 0
    return SpatialShiftLocalizationResult(
        arm_name=arm_name,
        shift_meters=shift_meters,
        metric_name=metric_name,
        real_score=round(mean_real, 6),
        shifted_score=round(mean_shifted, 6),
        score_drop=round(mean_drop, 6),
        n_incidents=n_inc,
        n_incidents_dropped=n_dropped,
        drop_fraction=round(drop_frac, 4),
        min_expected_drop=min_expected_drop,
        min_drop_fraction=min_drop_fraction,
        real_within_100m_pair_acc=real_within_100m_pair_acc,
        shifted_within_100m_pair_acc=shifted_within_100m_pair_acc,
        max_shifted_pair_acc=max_shifted_pair_acc,
        passed=passed,
        status="PASS" if passed else "FAIL",
        reasons=reasons,
    )


def evaluate_spatial_shift_from_predictions(
    *,
    arm_name: str,
    incident_ids: Sequence[str],
    y_binary: ArrayLike,
    real_scores: ArrayLike,
    shifted_scores: ArrayLike,
    shift_meters: float = 100.0,
    min_expected_drop: float = 0.05,
    min_drop_fraction: float = 0.75,
) -> SpatialShiftLocalizationResult:
    """Compute per-incident AUROCs from row-level predictions and run the +100 m shift check."""
    inc_arr = np.asarray([str(i) for i in incident_ids], dtype=object)
    y_arr = np.asarray(y_binary, dtype=np.int64)
    r_arr = np.asarray(real_scores, dtype=np.float64)
    s_arr = np.asarray(shifted_scores, dtype=np.float64)
    n = len(inc_arr)
    if not (len(y_arr) == n and len(r_arr) == n and len(s_arr) == n):
        raise ValueError("incident_ids, y_binary, real_scores, and shifted_scores must align.")

    real_by_inc: dict[str, float] = {}
    shuf_by_inc: dict[str, float] = {}
    for inc in sorted(set(inc_arr.tolist())):
        m = inc_arr == inc
        ra = _binary_auroc(y_arr[m], r_arr[m])
        sa = _binary_auroc(y_arr[m], s_arr[m])
        if ra is not None and sa is not None:
            real_by_inc[inc] = ra
            shuf_by_inc[inc] = sa

    return evaluate_spatial_shift_localization(
        arm_name=arm_name,
        real_incident_scores=real_by_inc,
        shifted_incident_scores=shuf_by_inc,
        shift_meters=shift_meters,
        metric_name="mean_incident_auroc",
        min_expected_drop=min_expected_drop,
        min_drop_fraction=min_drop_fraction,
    )
