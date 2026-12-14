"""End-to-end automated label-perturbation leakage auditing.

Perturbs held-out and optional future-year labels *before* preprocessing,
feature generation, model fitting, calibration, and top-k address selection,
then checks strict invariance across every stage of the pipeline:
- earlier training-row derived features (catching cross-year LOFO feature leaks
  such as the historical Mosquito day+7 ``prefire_lofo`` fallback leak),
- held-out target features,
- held-out prediction scores,
- calibration thresholds,
- top-k selected addresses and discrete triage actions,
- observation/label arrival-time gates.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.linear_model import LogisticRegression

from honua_fire.checks.leakage_canary import hash_array_canonical
from honua_fire.contracts import CheckFamily, CheckResult, CheckSeverity, CheckStatus

PerturbationKind = Literal[
    "shuffle_within_heldout",
    "complement_binary",
    "all_ones_or_zeros",
    "future_cohort_flip",
]


class PipelineStageSnapshot(BaseModel):
    """Captured outputs of one full pipeline execution from raw input tables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    heldout_unit_ids: tuple[str, ...]
    heldout_scores: tuple[float, ...]
    selected_top_k_ids: tuple[str, ...] = ()
    final_actions: tuple[str, ...] = ()
    thresholds: dict[str, float] = Field(default_factory=dict)
    training_feature_row_hashes: dict[str, str] = Field(default_factory=dict)
    target_feature_row_hashes: dict[str, str] = Field(default_factory=dict)
    label_timestamps_violated: int = Field(default=0, ge=0)


class PerturbationAuditResult(BaseModel):
    """Stage-by-stage diff produced by one pre-preprocessing label perturbation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    perturbation: PerturbationKind
    changed_labels: int = Field(ge=0)
    changed_training_feature_rows: int = Field(ge=0)
    changed_target_feature_rows: int = Field(ge=0)
    changed_scores: int = Field(ge=0)
    median_abs_score_diff: float = Field(ge=0.0)
    max_abs_score_diff: float = Field(ge=0.0)
    thresholds_changed: tuple[str, ...] = ()
    replaced_in_top_k: int = Field(ge=0)
    changed_actions: int = Field(ge=0)
    label_timestamps_violated: int = Field(ge=0)
    first_leaking_stage: str | None = None
    isolated: bool


class EndToEndLeakageReport(BaseModel):
    """Aggregate pre-preprocessing isolation audit across all configured perturbations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline_name: str = Field(min_length=1)
    heldout_group: str = Field(min_length=1)
    n_heldout_units: int = Field(ge=1)
    determinism_verified: bool
    decisions_checked: bool = False
    isolated: bool
    status: CheckStatus
    first_leaking_stage: str | None = None
    perturbations: tuple[PerturbationAuditResult, ...]
    summary: str

    def to_check_result(self, check_id: str = "g4_end_to_end_leakage_audit") -> CheckResult:
        """Convert this audit into a standard Plan v4 G4_LEAKAGE CheckResult."""
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.G4_LEAKAGE,
            status=self.status,
            severity=CheckSeverity.REQUIRED,
            reason=self.summary,
            details={
                "pipeline_name": self.pipeline_name,
                "heldout_group": self.heldout_group,
                "n_heldout_units": self.n_heldout_units,
                "determinism_verified": self.determinism_verified,
                "decisions_checked": self.decisions_checked,
                "isolated": self.isolated,
                "first_leaking_stage": self.first_leaking_stage,
                "perturbations": [p.model_dump(mode="json") for p in self.perturbations],
            },
        )


def perturb_binary_labels(
    df: pd.DataFrame,
    *,
    mask: np.ndarray,
    label_col: str,
    kind: PerturbationKind,
    seed: int = 42,
) -> tuple[pd.DataFrame, int]:
    """Return a deep-copied DataFrame with binary labels perturbed on ``mask`` only."""
    out = df.copy(deep=True)
    binary_mask = mask & out[label_col].isin([0, 1]).to_numpy()
    idx = np.flatnonzero(binary_mask)
    if len(idx) == 0:
        raise ValueError(f"No binary labels found in {label_col!r} for perturbation {kind!r}.")

    original = out[label_col].to_numpy().copy()
    updated = original.copy()
    if kind == "shuffle_within_heldout":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(original[idx])
        if np.array_equal(perm, original[idx]) and len(np.unique(original[idx])) > 1:
            perm = np.roll(original[idx], 1)
        updated[idx] = perm
    elif kind == "all_ones_or_zeros":
        target_val = 0 if np.all(original[idx].astype(int) == 1) else 1
        updated[idx] = target_val
    else:
        updated[idx] = 1 - original[idx].astype(int)

    out[label_col] = updated
    n_changed = int(np.sum(updated[idx] != original[idx]))
    return out, n_changed


def hash_feature_rows(
    df: pd.DataFrame,
    *,
    unit_id_col: str,
    feature_cols: list[str],
) -> dict[str, str]:
    """Hash each row's feature vector canonically keyed by stable unit ID."""
    hashes: dict[str, str] = {}
    vals = df[feature_cols].to_numpy(dtype=float)
    ids = df[unit_id_col].astype(str).tolist()
    for uid, row in zip(ids, vals, strict=True):
        hashes[uid] = hash_array_canonical(row)
    return hashes


def _count_hash_changes(base: dict[str, str], pert: dict[str, str]) -> int:
    keys = set(base.keys()) | set(pert.keys())
    return sum(1 for key in keys if base.get(key) != pert.get(key))


def _first_stage_from_diffs(
    *,
    train_changed: int,
    target_changed: int,
    scores_changed: int,
    thresholds_changed: tuple[str, ...],
    topk_replaced: int,
    actions_changed: int,
    timestamps_violated: int,
) -> str | None:
    stages = [
        ("arrival_time_gate", timestamps_violated > 0),
        ("training_features", train_changed > 0),
        ("target_features", target_changed > 0),
        ("model_scores", scores_changed > 0),
        ("calibration_thresholds", len(thresholds_changed) > 0),
        ("top_k_selection", topk_replaced > 0),
        ("final_actions", actions_changed > 0),
    ]
    for name, violated in stages:
        if violated:
            return name
    return None


def _compare_snapshots(
    base: PipelineStageSnapshot,
    pert: PipelineStageSnapshot,
    *,
    perturbation: PerturbationKind,
    changed_labels: int,
    score_atol: float,
    threshold_atol: float,
) -> PerturbationAuditResult:
    train_changed = _count_hash_changes(
        base.training_feature_row_hashes, pert.training_feature_row_hashes
    )
    target_changed = _count_hash_changes(
        base.target_feature_row_hashes, pert.target_feature_row_hashes
    )
    if base.heldout_unit_ids != pert.heldout_unit_ids:
        return PerturbationAuditResult(
            perturbation=perturbation,
            changed_labels=changed_labels,
            changed_training_feature_rows=train_changed,
            changed_target_feature_rows=target_changed,
            changed_scores=len(set(base.heldout_unit_ids) ^ set(pert.heldout_unit_ids)),
            median_abs_score_diff=0.0,
            max_abs_score_diff=0.0,
            thresholds_changed=(),
            replaced_in_top_k=len(set(base.selected_top_k_ids) ^ set(pert.selected_top_k_ids)),
            changed_actions=0,
            label_timestamps_violated=pert.label_timestamps_violated,
            first_leaking_stage="heldout_roster_membership",
            isolated=False,
        )
    b_scores = np.asarray(base.heldout_scores, dtype=float)
    p_scores = np.asarray(pert.heldout_scores, dtype=float)
    abs_diffs = np.abs(p_scores - b_scores)
    scores_changed = int(np.sum(abs_diffs > score_atol))
    med_diff = float(np.median(abs_diffs)) if len(abs_diffs) else 0.0
    max_diff = float(np.max(abs_diffs)) if len(abs_diffs) else 0.0

    thr_keys = sorted(set(base.thresholds) | set(pert.thresholds))
    thr_changed = tuple(
        k
        for k in thr_keys
        if k not in base.thresholds
        or k not in pert.thresholds
        or abs(base.thresholds[k] - pert.thresholds[k]) > threshold_atol
    )
    topk_replaced = len(set(base.selected_top_k_ids) - set(pert.selected_top_k_ids))
    actions_changed = sum(
        1 for a, b in zip(base.final_actions, pert.final_actions, strict=True) if a != b
    )
    first_stage = _first_stage_from_diffs(
        train_changed=train_changed,
        target_changed=target_changed,
        scores_changed=scores_changed,
        thresholds_changed=thr_changed,
        topk_replaced=topk_replaced,
        actions_changed=actions_changed,
        timestamps_violated=pert.label_timestamps_violated,
    )
    return PerturbationAuditResult(
        perturbation=perturbation,
        changed_labels=changed_labels,
        changed_training_feature_rows=train_changed,
        changed_target_feature_rows=target_changed,
        changed_scores=scores_changed,
        median_abs_score_diff=med_diff,
        max_abs_score_diff=max_diff,
        thresholds_changed=thr_changed,
        replaced_in_top_k=topk_replaced,
        changed_actions=actions_changed,
        label_timestamps_violated=pert.label_timestamps_violated,
        first_leaking_stage=first_stage,
        isolated=first_stage is None,
    )


def _format_audit_summary(
    *,
    pipeline_name: str,
    heldout_group: str,
    n_perturbations: int,
    isolated: bool,
    decisions_checked: bool,
    first_stage: str | None,
) -> str:
    if isolated:
        note = "" if decisions_checked else " (scores-only snapshot; thresholds/actions not verified)"
        return (
            f"PASS: {pipeline_name!r} stayed strictly invariant across {n_perturbations} "
            f"pre-preprocessing perturbation(s) on {heldout_group!r}{note}."
        )
    return (
        f"FAIL: label leakage detected in {pipeline_name!r} at stage "
        f"{first_stage!r} on held-out group {heldout_group!r}."
    )


def run_end_to_end_leakage_audit(
    raw_df: pd.DataFrame,
    pipeline_fn: Callable[[pd.DataFrame], PipelineStageSnapshot],
    *,
    pipeline_name: str,
    group_col: str,
    heldout_group: str,
    label_col: str,
    year_col: str | None = None,
    target_year: int | None = None,
    perturbations: tuple[PerturbationKind, ...] = (
        "shuffle_within_heldout",
        "complement_binary",
        "all_ones_or_zeros",
    ),
    seed: int = 42,
    score_atol: float = 1e-12,
    threshold_atol: float = 1e-9,
    require_decision_trace: bool = False,
) -> EndToEndLeakageReport:
    """Run determinism + pre-preprocessing label perturbation invariance checks."""
    base_1 = pipeline_fn(raw_df.copy(deep=True))
    base_2 = pipeline_fn(raw_df.copy(deep=True))
    decisions_checked = bool(
        base_1.final_actions or base_1.selected_top_k_ids or base_1.thresholds
    )
    if base_1 != base_2:
        return EndToEndLeakageReport(
            pipeline_name=pipeline_name,
            heldout_group=heldout_group,
            n_heldout_units=len(base_1.heldout_unit_ids),
            determinism_verified=False,
            decisions_checked=decisions_checked,
            isolated=False,
            status=CheckStatus.FAIL,
            first_leaking_stage="nondeterministic_baseline",
            perturbations=(),
            summary=f"Pipeline {pipeline_name!r} is non-deterministic across identical copies.",
        )

    heldout_mask = (raw_df[group_col].astype(str) == str(heldout_group)).to_numpy()
    results: list[PerturbationAuditResult] = []
    for kind in perturbations:
        if kind == "future_cohort_flip":
            if year_col is None or target_year is None:
                raise ValueError("future_cohort_flip requires year_col and target_year.")
            mask = (raw_df[year_col].astype(int) > int(target_year)).to_numpy()
        else:
            mask = heldout_mask
        perturbed_df, n_changed = perturb_binary_labels(
            raw_df, mask=mask, label_col=label_col, kind=kind, seed=seed
        )
        pert_snap = pipeline_fn(perturbed_df)
        results.append(
            _compare_snapshots(
                base_1,
                pert_snap,
                perturbation=kind,
                changed_labels=n_changed,
                score_atol=score_atol,
                threshold_atol=threshold_atol,
            )
        )

    first_stage = next((r.first_leaking_stage for r in results if not r.isolated), None)
    if base_1.label_timestamps_violated > 0:
        first_stage = "arrival_time_gate"
    elif require_decision_trace and not decisions_checked and first_stage is None:
        first_stage = "missing_decision_trace"
    isolated = first_stage is None
    summary = _format_audit_summary(
        pipeline_name=pipeline_name,
        heldout_group=heldout_group,
        n_perturbations=len(results),
        isolated=isolated,
        decisions_checked=decisions_checked,
        first_stage=first_stage,
    )
    return EndToEndLeakageReport(
        pipeline_name=pipeline_name,
        heldout_group=heldout_group,
        n_heldout_units=len(base_1.heldout_unit_ids),
        determinism_verified=True,
        decisions_checked=decisions_checked,
        isolated=isolated,
        status=CheckStatus.PASS if isolated else CheckStatus.FAIL,
        first_leaking_stage=first_stage,
        perturbations=tuple(results),
        summary=summary,
    )


def build_mosquito_fallback_leak_fixture(
    *,
    n_earlier_fires: int = 8,
    n_per_earlier_fire: int = 45,
    n_target_units: int = 120,
    seed: int = 20261214,
) -> pd.DataFrame:
    """Build a deterministic offline fixture mirroring the Mosquito day+7 fallback leak.

    Includes earlier-year fires (2019–2021), a held-out 2022 target incident
    (``MOSQUITO_2022``) with fallback-routed structures, and a 2023 future fire
    so cross-year ``prefire_lofo`` leakage is directly reproducible offline.
    """
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for idx in range(n_earlier_fires):
        year = 2019 + (idx % 3)
        frames.append(_make_fire_frame(rng, f"PRIOR_{idx:02d}", year, n_per_earlier_fire))
    frames.append(_make_fire_frame(rng, "MOSQUITO_2022", 2022, n_target_units))
    frames.append(_make_fire_frame(rng, "FUTURE_2023", 2023, 50))
    return pd.concat(frames, ignore_index=True)


def _make_fire_frame(
    rng: np.random.Generator, incident_id: str, year: int, n_rows: int
) -> pd.DataFrame:
    slope = rng.normal(0.0, 1.0, size=n_rows)
    viirs = rng.normal(0.0, 1.0, size=n_rows)
    density = rng.normal(0.0, 1.0, size=n_rows)
    logits = -0.5 + 0.9 * slope + 0.8 * viirs - 0.35 * density
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n_rows) < probs).astype(int)
    return pd.DataFrame(
        {
            "unit_id": [f"{incident_id}_u{i:04d}" for i in range(n_rows)],
            "incident_id": incident_id,
            "year": year,
            "slope": slope,
            "viirs_heat": viirs,
            "density": density,
            "y_destroyed": y,
        }
    )


def make_fallback_lofo_pipeline(
    *,
    heldout_group: str = "MOSQUITO_2022",
    target_year: int = 2022,
    include_cross_year_prefire_lofo: bool,
    top_k: int = 30,
) -> Callable[[pd.DataFrame], PipelineStageSnapshot]:
    """Construct the leaky (cross-year LOFO) vs clean (strict prior-year) fallback pipeline."""

    def _run(raw_df: pd.DataFrame) -> PipelineStageSnapshot:
        df = raw_df.copy(deep=True)
        train_mask = df["year"] < target_year
        target_mask = df["incident_id"] == heldout_group
        base_cols = ["slope", "viirs_heat", "density"]
        feature_cols = list(base_cols)

        if include_cross_year_prefire_lofo:
            # Leaky historical mechanism: computes out-of-fire prefire_lofo across ALL years,
            # so earlier training fires' prefire_lofo uses held-out 2022 and future labels.
            prefire = np.zeros(len(df), dtype=float)
            for inc in sorted(df["incident_id"].unique()):
                fit_m = df["incident_id"] != inc
                eval_m = df["incident_id"] == inc
                clf = LogisticRegression(max_iter=200, solver="lbfgs")
                clf.fit(df.loc[fit_m, ["slope", "density"]], df.loc[fit_m, "y_destroyed"])
                prefire[eval_m.to_numpy()] = clf.predict_proba(
                    df.loc[eval_m, ["slope", "density"]]
                )[:, 1]
            df["prefire_lofo"] = prefire
            feature_cols.append("prefire_lofo")

        fallback = LogisticRegression(max_iter=200, solver="lbfgs")
        fallback.fit(df.loc[train_mask, feature_cols], df.loc[train_mask, "y_destroyed"])
        target_df = df.loc[target_mask].reset_index(drop=True)
        logits = fallback.decision_function(target_df[feature_cols]).astype(float)
        order = np.argsort(-logits, kind="mergesort")
        top_ids = tuple(str(target_df.loc[i, "unit_id"]) for i in order[:top_k])
        top_set = set(top_ids)
        actions = tuple("inspect" if uid in top_set else "defer" for uid in target_df["unit_id"])
        threshold = float(logits[order[min(top_k, len(order)) - 1]])
        return PipelineStageSnapshot(
            heldout_unit_ids=tuple(str(u) for u in target_df["unit_id"]),
            heldout_scores=tuple(float(v) for v in logits),
            selected_top_k_ids=top_ids,
            final_actions=actions,
            thresholds={"top_k_cutoff": threshold},
            training_feature_row_hashes=hash_feature_rows(
                df.loc[train_mask], unit_id_col="unit_id", feature_cols=feature_cols
            ),
            target_feature_row_hashes=hash_feature_rows(
                target_df, unit_id_col="unit_id", feature_cols=feature_cols
            ),
        )

    return _run


def run_mosquito_fallback_leak_regression(
    *,
    include_cross_year_prefire_lofo: bool,
) -> EndToEndLeakageReport:
    """Run the offline Mosquito day+7 fallback leak canary (leaky fails, clean passes)."""
    fixture = build_mosquito_fallback_leak_fixture()
    pipeline = make_fallback_lofo_pipeline(
        include_cross_year_prefire_lofo=include_cross_year_prefire_lofo
    )
    name = (
        "mosquito_fallback_leaky_cross_year_prefire_lofo"
        if include_cross_year_prefire_lofo
        else "mosquito_fallback_clean_no_cross_year_lofo"
    )
    return run_end_to_end_leakage_audit(
        fixture,
        pipeline,
        pipeline_name=name,
        group_col="incident_id",
        heldout_group="MOSQUITO_2022",
        label_col="y_destroyed",
        year_col="year",
        target_year=2022,
        perturbations=("shuffle_within_heldout", "complement_binary", "future_cohort_flip"),
    )
