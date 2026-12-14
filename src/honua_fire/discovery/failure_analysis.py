"""Automated failure analysis: where, when, and why wildfire models fail.

Stratifies paired performance across landscape regimes (preserving ``unknown``),
observation-coverage buckets, and cohort eras, and runs leave-one-cluster-out
influence checks to catch single-fire or two-fire outlier dominance (e.g., when
two fires supply >75% of an apparent aggregate gain).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

FailureSeverity = Literal["high", "medium", "low"]


class StratumFailureRow(BaseModel):
    """Performance breakdown for one regime, coverage, or temporal stratum."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis: str
    stratum: str
    n_incidents: int = Field(ge=1)
    mean_gain: float
    win_rate: float = Field(ge=0.0, le=1.0)
    worst_incident_id: str
    worst_incident_gain: float
    sign_reversed_vs_overall: bool


class OutlierInfluenceSummary(BaseModel):
    """Leave-one-out and top-k concentration checks on paired incident gains."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_incidents: int = Field(ge=1)
    total_net_gain: float
    top_1_incident_id: str
    top_1_gain: float
    top_2_incident_ids: tuple[str, ...]
    top_2_share_of_positive_net_gain: float | None = None
    loo_min_mean_gain: float
    loo_max_mean_gain: float
    sign_flips_on_single_deletion: bool
    dominated_by_few_incidents: bool


class FailureModeFinding(BaseModel):
    """Structured explanation of a concrete model failure pattern."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    severity: FailureSeverity
    title: str
    evidence: str
    suggested_next_experiment: str


class AutomatedFailureReport(BaseModel):
    """Complete automated failure diagnosis for one model-vs-baseline comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparison_name: str = Field(min_length=1)
    n_incidents: int = Field(ge=1)
    overall_mean_gain: float
    overall_win_rate: float = Field(ge=0.0, le=1.0)
    influence: OutlierInfluenceSummary
    strata: tuple[StratumFailureRow, ...]
    findings: tuple[FailureModeFinding, ...]


def _bucket_coverage(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "coverage_unknown"
    v = float(value)
    if v <= 0.0:
        return "0pct_outage"
    if v <= 0.25:
        return "1_to_25pct"
    if v <= 0.75:
        return "25_to_75pct"
    return "gt_75pct"


def _compute_influence(
    incident_ids: Sequence[str],
    gains: np.ndarray,
    *,
    dominance_share_threshold: float = 0.50,
) -> OutlierInfluenceSummary:
    n = len(gains)
    total = float(np.sum(gains))
    mean_all = total / float(n)
    order = np.argsort(-gains, kind="mergesort")
    top1_idx = int(order[0])
    top2_idx = [int(i) for i in order[: min(2, n)]]
    top2_sum = float(np.sum(gains[top2_idx]))
    top2_share = round(top2_sum / total, 4) if total > 1e-9 else None

    if n > 1:
        loo_means = [(total - float(g)) / float(n - 1) for g in gains]
        loo_min, loo_max = float(min(loo_means)), float(max(loo_means))
        sign_flip = bool((mean_all > 0.0 and loo_min <= 0.0) or (mean_all < 0.0 and loo_max >= 0.0))
    else:
        loo_min = loo_max = mean_all
        sign_flip = False

    dominated = bool(
        (top2_share is not None and top2_share >= dominance_share_threshold and n >= 5)
        or sign_flip
    )
    return OutlierInfluenceSummary(
        n_incidents=n,
        total_net_gain=round(total, 4),
        top_1_incident_id=str(incident_ids[top1_idx]),
        top_1_gain=round(float(gains[top1_idx]), 4),
        top_2_incident_ids=tuple(str(incident_ids[i]) for i in top2_idx),
        top_2_share_of_positive_net_gain=top2_share,
        loo_min_mean_gain=round(loo_min, 4),
        loo_max_mean_gain=round(loo_max, 4),
        sign_flips_on_single_deletion=sign_flip,
        dominated_by_few_incidents=dominated,
    )


def _stratify_axis(
    df: pd.DataFrame,
    *,
    axis: str,
    col: str,
    incident_col: str,
    gain_col: str,
    overall_mean: float,
) -> list[StratumFailureRow]:
    rows: list[StratumFailureRow] = []
    labels = df[col].fillna("unknown").astype(str)
    work = df.assign(_stratum=labels)
    for stratum, grp in work.groupby("_stratum", sort=True):
        vals = grp[gain_col].to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        worst_pos = int(np.argmin(vals))
        worst_id = str(grp[incident_col].iloc[worst_pos])
        reversed_sign = bool(
            (overall_mean > 1e-9 and mean_v < -1e-9) or (overall_mean < -1e-9 and mean_v > 1e-9)
        )
        rows.append(
            StratumFailureRow(
                axis=axis,
                stratum=str(stratum),
                n_incidents=len(grp),
                mean_gain=round(mean_v, 4),
                win_rate=round(float(np.mean(vals > 1e-9)), 4),
                worst_incident_id=worst_id,
                worst_incident_gain=round(float(vals[worst_pos]), 4),
                sign_reversed_vs_overall=reversed_sign,
            )
        )
    return rows


def _synthesize_findings(
    overall_mean: float,
    influence: OutlierInfluenceSummary,
    strata: Sequence[StratumFailureRow],
) -> list[FailureModeFinding]:
    findings: list[FailureModeFinding] = []
    if influence.dominated_by_few_incidents:
        share_txt = (
            f"{influence.top_2_share_of_positive_net_gain:.1%}"
            if influence.top_2_share_of_positive_net_gain is not None
            else "N/A"
        )
        findings.append(
            FailureModeFinding(
                code="OUTLIER_INCIDENT_DOMINANCE",
                severity="high",
                title="Aggregate gain is fragile to 1–2 dominant incidents",
                evidence=(
                    f"Top 2 incidents {list(influence.top_2_incident_ids)} account for "
                    f"{share_txt} of net gain; LOO mean spans "
                    f"[{influence.loo_min_mean_gain:+.4f}, {influence.loo_max_mean_gain:+.4f}]."
                ),
                suggested_next_experiment=(
                    "Inspect top-leverage fires for roster/coverage anomalies and require "
                    "leave-one-cluster-out sign stability before promotion."
                ),
            )
        )

    outage_rows = [s for s in strata if s.axis == "coverage_bucket" and s.stratum == "0pct_outage"]
    if outage_rows and outage_rows[0].mean_gain <= 0.0:
        r = outage_rows[0]
        findings.append(
            FailureModeFinding(
                code="SENSOR_OUTAGE_FAILURE",
                severity="high",
                title="Model fails or provides zero lift under sensor outage",
                evidence=(
                    f"{r.n_incidents} zero-coverage incident(s) averaged "
                    f"{r.mean_gain:+.4f} gain (win rate {r.win_rate:.1%})."
                ),
                suggested_next_experiment=(
                    "Test SAR/thermal fallback or local neighborhood report adaptation "
                    "explicitly gated on sensor availability."
                ),
            )
        )

    for row in strata:
        if row.sign_reversed_vs_overall and row.n_incidents >= 3 and row.mean_gain < 0.0:
            findings.append(
                FailureModeFinding(
                    code="REGIME_SIGN_REVERSAL",
                    severity="medium",
                    title=f"Negative transfer in {row.axis}={row.stratum}",
                    evidence=(
                        f"Stratum {row.stratum!r} (n={row.n_incidents}) averaged "
                        f"{row.mean_gain:+.4f} vs overall {overall_mean:+.4f} "
                        f"(worst: {row.worst_incident_id} at {row.worst_incident_gain:+.4f})."
                    ),
                    suggested_next_experiment=(
                        f"Evaluate partial pooling or explicit fallback for {row.stratum!r} "
                        "instead of deploying a single unadapted global model."
                    ),
                )
            )
    return findings


def run_automated_failure_analysis(
    rows: pd.DataFrame,
    *,
    comparison_name: str,
    incident_col: str = "incident_id",
    candidate_col: str = "candidate_score",
    baseline_col: str = "baseline_score",
    higher_is_better: bool = True,
    landscape_col: str | None = "landscape_class",
    coverage_col: str | None = "optical_usable_share",
    era_col: str | None = "era",
    dominance_share_threshold: float = 0.50,
) -> AutomatedFailureReport:
    """Stratify errors, compute outlier leverage, and emit ranked failure hypotheses."""
    required = {incident_col, candidate_col, baseline_col}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Missing required columns for failure analysis: {missing}")
    if len(rows) == 0:
        raise ValueError("rows must contain at least one incident.")

    work = rows.copy()
    cand = work[candidate_col].to_numpy(dtype=float)
    base = work[baseline_col].to_numpy(dtype=float)
    gains = (cand - base) if higher_is_better else (base - cand)
    work["_gain"] = gains

    overall_mean = float(np.mean(gains))
    overall_win = float(np.mean(gains > 1e-9))
    influence = _compute_influence(
        work[incident_col].astype(str).tolist(),
        gains,
        dominance_share_threshold=dominance_share_threshold,
    )

    strata: list[StratumFailureRow] = []
    if landscape_col and landscape_col in work.columns:
        strata.extend(
            _stratify_axis(
                work,
                axis="landscape",
                col=landscape_col,
                incident_col=incident_col,
                gain_col="_gain",
                overall_mean=overall_mean,
            )
        )
    if coverage_col and coverage_col in work.columns:
        work["_cov_bucket"] = [_bucket_coverage(v) for v in work[coverage_col].tolist()]
        strata.extend(
            _stratify_axis(
                work,
                axis="coverage_bucket",
                col="_cov_bucket",
                incident_col=incident_col,
                gain_col="_gain",
                overall_mean=overall_mean,
            )
        )
    if era_col and era_col in work.columns:
        strata.extend(
            _stratify_axis(
                work,
                axis="era",
                col=era_col,
                incident_col=incident_col,
                gain_col="_gain",
                overall_mean=overall_mean,
            )
        )

    findings = _synthesize_findings(overall_mean, influence, strata)
    return AutomatedFailureReport(
        comparison_name=comparison_name,
        n_incidents=len(work),
        overall_mean_gain=round(overall_mean, 4),
        overall_win_rate=round(overall_win, 4),
        influence=influence,
        strata=tuple(strata),
        findings=tuple(findings),
    )
