"""G4 Held-Out Label-Flip Leakage Canary (Plan v4 Section 3 E5 & Section 4 G4).

Protocol:
1. Run the unchanged pipeline twice with fresh caches to verify determinism.
2. Flip held-out binary labels at ingestion on a deep copy, invalidate derived
   caches, and rerun all available fitted, threshold-selection, calibration,
   and decision stages while keeping true scoring labels sealed outside.
3. Align baseline and perturbed traces by stable unit ID and compare:
   - held-out scores (exact bit equality + declared numeric tolerance),
   - thresholds (declared numeric tolerance),
   - eligibility masks (exact equality),
   - abstention masks (exact equality),
   - final discrete actions (exact equality),
   - ordered stage digests (to pinpoint the first affected stage).
4. Trigger ``LABEL_LEAKAGE_DETECTED`` whenever ANY held-out decision, mask,
   threshold, score, or stage output changes — even when final held-out
   scores are bit-exact identical.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from honua_fire.contracts import CheckFamily, CheckResult, CheckSeverity, CheckStatus

CanaryCode = Literal[
    "PASS",
    "LABEL_LEAKAGE_DETECTED",
    "NONDETERMINISTIC_PIPELINE",
    "INVALID_CANARY_INPUT",
]


def hash_array_canonical(values: np.ndarray | list[Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a 1D/ND numpy array or list."""
    arr = np.asarray(values)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(str(arr.shape).encode("utf-8"))
    if arr.dtype.kind in ("U", "S", "O"):
        payload = json.dumps(arr.tolist(), separators=(",", ":"), ensure_ascii=True)
        h.update(payload.encode("utf-8"))
    else:
        # Normalize -0.0 -> +0.0 for floating arrays to keep canonical hashing stable
        if arr.dtype.kind == "f":
            arr = np.where(arr == 0.0, 0.0, arr)
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def hash_mapping_canonical(mapping: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a JSON-serializable mapping."""
    payload = json.dumps(mapping, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class StageTrace(BaseModel):
    """Captured outputs of one pipeline execution on the held-out group."""

    model_config = ConfigDict(frozen=True)

    unit_ids: list[str]
    held_out_scores: list[float]
    thresholds: dict[str, float] = Field(default_factory=dict)
    eligibility_mask: list[bool]
    abstention_mask: list[bool]
    final_actions: list[str]
    stage_digests: dict[str, str] = Field(default_factory=dict)
    extra_stage_values: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_lengths(self) -> StageTrace:
        n = len(self.unit_ids)
        if len(set(self.unit_ids)) != n:
            raise ValueError("StageTrace.unit_ids must contain unique stable IDs.")
        for field_name in (
            "held_out_scores",
            "eligibility_mask",
            "abstention_mask",
            "final_actions",
        ):
            if len(getattr(self, field_name)) != n:
                raise ValueError(
                    f"StageTrace.{field_name} length ({len(getattr(self, field_name))}) "
                    f"must equal unit_ids length ({n})."
                )
        return self


class StageDiff(BaseModel):
    """Comparison record for a single pipeline stage."""

    model_config = ConfigDict(frozen=True)

    stage: str
    changed: bool
    detail: str


class LeakageCanaryResult(BaseModel):
    """Structured result of the G4 held-out label-flip leakage canary."""

    model_config = ConfigDict(frozen=True)

    status: CheckStatus
    code: CanaryCode
    held_out_group: str
    n_held_out_units: int
    n_labels_flipped: int
    determinism_verified: bool
    cache_invalidated: bool
    scoring_labels_sealed: bool
    held_out_scores_bit_exact: bool
    held_out_scores_max_abs_diff: float
    n_scores_changed: int
    thresholds_changed: dict[str, tuple[float | None, float | None]] = Field(
        default_factory=dict
    )
    n_eligibility_changed: int
    n_abstentions_changed: int
    n_decisions_changed: int
    changed_unit_ids: list[str] = Field(default_factory=list)
    action_transitions: dict[str, int] = Field(default_factory=dict)
    first_affected_stage: str | None = None
    stage_diffs: list[StageDiff] = Field(default_factory=list)
    numeric_atol: float
    summary: str

    def to_check_result(self, check_id: str = "g4_leakage_label_canary") -> CheckResult:
        """Convert this canary outcome into a standard contracts.CheckResult."""
        return CheckResult(
            check_id=check_id,
            family=CheckFamily.G4_LEAKAGE,
            status=self.status,
            severity=CheckSeverity.REQUIRED,
            reason=self.summary,
            details={
                "code": self.code,
                "held_out_group": self.held_out_group,
                "n_held_out_units": self.n_held_out_units,
                "n_labels_flipped": self.n_labels_flipped,
                "determinism_verified": self.determinism_verified,
                "held_out_scores_bit_exact": self.held_out_scores_bit_exact,
                "held_out_scores_max_abs_diff": self.held_out_scores_max_abs_diff,
                "n_scores_changed": self.n_scores_changed,
                "n_eligibility_changed": self.n_eligibility_changed,
                "n_abstentions_changed": self.n_abstentions_changed,
                "n_decisions_changed": self.n_decisions_changed,
                "first_affected_stage": self.first_affected_stage,
                "action_transitions": dict(self.action_transitions),
            },
        )


def _align_trace_by_id(trace: StageTrace, ordered_ids: list[str]) -> StageTrace:
    """Reorder a StageTrace to match ``ordered_ids`` by stable unit ID."""
    if trace.unit_ids == ordered_ids:
        return trace
    index = {uid: i for i, uid in enumerate(trace.unit_ids)}
    if set(index.keys()) != set(ordered_ids):
        raise ValueError("StageTrace unit_ids do not match across pipeline runs.")
    perm = [index[uid] for uid in ordered_ids]
    return StageTrace(
        unit_ids=ordered_ids,
        held_out_scores=[trace.held_out_scores[i] for i in perm],
        thresholds=dict(trace.thresholds),
        eligibility_mask=[trace.eligibility_mask[i] for i in perm],
        abstention_mask=[trace.abstention_mask[i] for i in perm],
        final_actions=[trace.final_actions[i] for i in perm],
        stage_digests=dict(trace.stage_digests),
        extra_stage_values=dict(trace.extra_stage_values),
    )


def _compare_traces(
    base: StageTrace,
    other: StageTrace,
    *,
    numeric_atol: float,
) -> dict[str, Any]:
    """Compare two StageTraces aligned by stable unit ID."""
    ordered_ids = sorted(base.unit_ids)
    a = _align_trace_by_id(base, ordered_ids)
    b = _align_trace_by_id(other, ordered_ids)

    s_a = np.asarray(a.held_out_scores, dtype=np.float64)
    s_b = np.asarray(b.held_out_scores, dtype=np.float64)
    scores_bit_exact = bool(np.array_equal(s_a, s_b, equal_nan=True))
    both_finite = np.isfinite(s_a) & np.isfinite(s_b)
    nan_mismatch = np.isnan(s_a) != np.isnan(s_b)
    abs_diffs = np.zeros_like(s_a)
    abs_diffs[both_finite] = np.abs(s_a[both_finite] - s_b[both_finite])
    abs_diffs[nan_mismatch] = np.inf
    max_abs_diff = float(np.max(abs_diffs)) if len(abs_diffs) > 0 else 0.0
    n_scores_changed = int(np.sum((abs_diffs > numeric_atol) | nan_mismatch))

    all_thr_keys = sorted(set(a.thresholds.keys()) | set(b.thresholds.keys()))
    thresholds_changed: dict[str, tuple[float | None, float | None]] = {}
    for k in all_thr_keys:
        va = a.thresholds.get(k)
        vb = b.thresholds.get(k)
        if va is None or vb is None:
            thresholds_changed[k] = (va, vb)
        elif not (np.isnan(va) and np.isnan(vb)) and (
            np.isnan(va) != np.isnan(vb) or abs(va - vb) > numeric_atol
        ):
            thresholds_changed[k] = (float(va), float(vb))

    elig_a = np.asarray(a.eligibility_mask, dtype=bool)
    elig_b = np.asarray(b.eligibility_mask, dtype=bool)
    n_elig_changed = int(np.sum(elig_a != elig_b))

    abst_a = np.asarray(a.abstention_mask, dtype=bool)
    abst_b = np.asarray(b.abstention_mask, dtype=bool)
    n_abst_changed = int(np.sum(abst_a != abst_b))

    changed_ids: list[str] = []
    transitions: Counter[str] = Counter()
    for uid, act_a, act_b in zip(
        ordered_ids, a.final_actions, b.final_actions, strict=True
    ):
        if act_a != act_b:
            changed_ids.append(uid)
            transitions[f"{act_a}->{act_b}"] += 1

    # Ordered stage audit: preserve declared digest order, then standard output stages
    stage_diffs: list[StageDiff] = []
    seen_stages: set[str] = set()
    for stage_name in list(a.stage_digests.keys()) + [
        k for k in b.stage_digests.keys() if k not in a.stage_digests
    ]:
        seen_stages.add(stage_name)
        da = a.stage_digests.get(stage_name)
        db = b.stage_digests.get(stage_name)
        changed = da != db
        detail = (
            "digest unchanged"
            if not changed
            else f"digest changed ({(da or 'missing')[:12]} -> {(db or 'missing')[:12]})"
        )
        stage_diffs.append(StageDiff(stage=stage_name, changed=changed, detail=detail))

    if "held_out_scores" not in seen_stages:
        stage_diffs.append(
            StageDiff(
                stage="held_out_scores",
                changed=n_scores_changed > 0,
                detail=(
                    "bit-exact identical (max_abs_diff=0.0)"
                    if scores_bit_exact
                    else f"{n_scores_changed} changed (max_abs_diff={max_abs_diff:.3e})"
                ),
            )
        )
    if "thresholds" not in seen_stages:
        stage_diffs.append(
            StageDiff(
                stage="thresholds",
                changed=len(thresholds_changed) > 0,
                detail=(
                    "unchanged"
                    if not thresholds_changed
                    else f"changed: {sorted(thresholds_changed.keys())}"
                ),
            )
        )
    if "eligibility_mask" not in seen_stages:
        stage_diffs.append(
            StageDiff(
                stage="eligibility_mask",
                changed=n_elig_changed > 0,
                detail=f"{n_elig_changed} units changed",
            )
        )
    if "abstention_mask" not in seen_stages:
        stage_diffs.append(
            StageDiff(
                stage="abstention_mask",
                changed=n_abst_changed > 0,
                detail=f"{n_abst_changed} units changed",
            )
        )
    if "final_actions" not in seen_stages:
        stage_diffs.append(
            StageDiff(
                stage="final_actions",
                changed=len(changed_ids) > 0,
                detail=f"{len(changed_ids)} decisions changed",
            )
        )

    first_affected = next((sd.stage for sd in stage_diffs if sd.changed), None)
    any_changed = (
        n_scores_changed > 0
        or len(thresholds_changed) > 0
        or n_elig_changed > 0
        or n_abst_changed > 0
        or len(changed_ids) > 0
        or any(sd.changed for sd in stage_diffs)
    )

    return {
        "any_changed": any_changed,
        "scores_bit_exact": scores_bit_exact,
        "max_abs_diff": max_abs_diff,
        "n_scores_changed": n_scores_changed,
        "thresholds_changed": thresholds_changed,
        "n_eligibility_changed": n_elig_changed,
        "n_abstentions_changed": n_abst_changed,
        "n_decisions_changed": len(changed_ids),
        "changed_unit_ids": changed_ids,
        "action_transitions": dict(sorted(transitions.items())),
        "first_affected_stage": first_affected,
        "stage_diffs": stage_diffs,
    }


PipelineCallable = Callable[[pd.DataFrame, np.ndarray, dict[str, Any]], StageTrace]


def run_leakage_canary_with_trace(
    df: pd.DataFrame,
    pipeline_fn: PipelineCallable,
    *,
    group_col: str,
    held_out_group: str,
    label_col: str = "y_dest",
    binary_mask_col: str | None = "is_bin",
    numeric_atol: float = 1e-12,
) -> tuple[LeakageCanaryResult, StageTrace | None]:
    """Run the G4 leakage canary and also return the baseline StageTrace (if executed)."""
    if group_col not in df.columns or label_col not in df.columns:
        return (
            LeakageCanaryResult(
                status=CheckStatus.FAIL,
                code="INVALID_CANARY_INPUT",
                held_out_group=held_out_group,
                n_held_out_units=0,
                n_labels_flipped=0,
                determinism_verified=False,
                cache_invalidated=False,
                scoring_labels_sealed=True,
                held_out_scores_bit_exact=False,
                held_out_scores_max_abs_diff=float("nan"),
                n_scores_changed=0,
                n_eligibility_changed=0,
                n_abstentions_changed=0,
                n_decisions_changed=0,
                numeric_atol=numeric_atol,
                summary=f"Missing required column(s): {group_col!r} or {label_col!r}.",
            ),
            None,
        )

    held_out_mask = (df[group_col].astype(str) == str(held_out_group)).to_numpy(dtype=bool)
    n_held_out = int(np.sum(held_out_mask))
    if n_held_out == 0 or n_held_out == len(df):
        return (
            LeakageCanaryResult(
                status=CheckStatus.FAIL,
                code="INVALID_CANARY_INPUT",
                held_out_group=held_out_group,
                n_held_out_units=n_held_out,
                n_labels_flipped=0,
                determinism_verified=False,
                cache_invalidated=False,
                scoring_labels_sealed=True,
                held_out_scores_bit_exact=False,
                held_out_scores_max_abs_diff=float("nan"),
                n_scores_changed=0,
                n_eligibility_changed=0,
                n_abstentions_changed=0,
                n_decisions_changed=0,
                numeric_atol=numeric_atol,
                summary=(
                    f"Invalid held-out split for group {held_out_group!r}: "
                    f"{n_held_out}/{len(df)} rows."
                ),
            ),
            None,
        )

    # Seal true scoring labels outside the pipeline (never modified)
    _sealed_true_labels = df.loc[held_out_mask, label_col].to_numpy(dtype=bool).copy()
    assert len(_sealed_true_labels) == n_held_out

    # Step 1: Run unchanged pipeline TWICE with fresh caches to verify determinism
    trace_base_1 = pipeline_fn(df.copy(deep=True), held_out_mask.copy(), {})
    trace_base_2 = pipeline_fn(df.copy(deep=True), held_out_mask.copy(), {})
    det_cmp = _compare_traces(trace_base_1, trace_base_2, numeric_atol=numeric_atol)

    if det_cmp["any_changed"]:
        return (
            LeakageCanaryResult(
                status=CheckStatus.FAIL,
                code="NONDETERMINISTIC_PIPELINE",
                held_out_group=held_out_group,
                n_held_out_units=n_held_out,
                n_labels_flipped=0,
                determinism_verified=False,
                cache_invalidated=True,
                scoring_labels_sealed=True,
                held_out_scores_bit_exact=det_cmp["scores_bit_exact"],
                held_out_scores_max_abs_diff=det_cmp["max_abs_diff"],
                n_scores_changed=det_cmp["n_scores_changed"],
                thresholds_changed=det_cmp["thresholds_changed"],
                n_eligibility_changed=det_cmp["n_eligibility_changed"],
                n_abstentions_changed=det_cmp["n_abstentions_changed"],
                n_decisions_changed=det_cmp["n_decisions_changed"],
                changed_unit_ids=det_cmp["changed_unit_ids"],
                action_transitions=det_cmp["action_transitions"],
                first_affected_stage=det_cmp["first_affected_stage"],
                stage_diffs=det_cmp["stage_diffs"],
                numeric_atol=numeric_atol,
                summary=(
                    f"NONDETERMINISTIC_PIPELINE on {held_out_group!r}: two identical "
                    f"baseline runs diverged at stage {det_cmp['first_affected_stage']!r} "
                    f"({det_cmp['n_decisions_changed']} decisions differed)."
                ),
            ),
            trace_base_1,
        )

    # Step 2: Flip held-out binary labels at ingestion, invalidate derived caches, rerun
    df_flipped = df.copy(deep=True)
    if binary_mask_col is not None and binary_mask_col in df_flipped.columns:
        flip_mask = held_out_mask & df_flipped[binary_mask_col].to_numpy(dtype=bool)
    else:
        flip_mask = held_out_mask.copy()

    n_flipped = int(np.sum(flip_mask))
    if n_flipped == 0:
        return (
            LeakageCanaryResult(
                status=CheckStatus.FAIL,
                code="INVALID_CANARY_INPUT",
                held_out_group=held_out_group,
                n_held_out_units=n_held_out,
                n_labels_flipped=0,
                determinism_verified=True,
                cache_invalidated=True,
                scoring_labels_sealed=True,
                held_out_scores_bit_exact=True,
                held_out_scores_max_abs_diff=0.0,
                n_scores_changed=0,
                n_eligibility_changed=0,
                n_abstentions_changed=0,
                n_decisions_changed=0,
                numeric_atol=numeric_atol,
                summary=f"No eligible binary labels to flip in held-out group {held_out_group!r}.",
            ),
            trace_base_1,
        )

    orig_vals = df_flipped[label_col].to_numpy(dtype=bool).copy()
    orig_vals[flip_mask] = ~orig_vals[flip_mask]
    if pd.api.types.is_bool_dtype(df_flipped[label_col].dtype):
        df_flipped[label_col] = orig_vals
    else:
        df_flipped[label_col] = orig_vals.astype(df_flipped[label_col].dtype)

    # Pass a fresh empty cache dictionary to guarantee derived cache invalidation
    trace_flipped = pipeline_fn(df_flipped, held_out_mask.copy(), {})

    # Step 3: Compare baseline vs flipped by stable ID
    cmp = _compare_traces(trace_base_1, trace_flipped, numeric_atol=numeric_atol)

    if cmp["any_changed"]:
        score_note = (
            "held-out scores remained BIT-EXACT identical (max_abs_diff=0.0)"
            if cmp["scores_bit_exact"]
            else f"{cmp['n_scores_changed']} held-out scores changed (max_abs_diff={cmp['max_abs_diff']:.3e})"
        )
        summary = (
            f"LABEL_LEAKAGE_DETECTED on {held_out_group!r}: flipping {n_flipped} "
            f"held-out binary labels changed {cmp['n_decisions_changed']} held-out "
            f"decisions ({cmp['action_transitions']}) and "
            f"{len(cmp['thresholds_changed'])} threshold(s) while {score_note}. "
            f"First affected stage: {cmp['first_affected_stage']!r}."
        )
        return (
            LeakageCanaryResult(
                status=CheckStatus.FAIL,
                code="LABEL_LEAKAGE_DETECTED",
                held_out_group=held_out_group,
                n_held_out_units=n_held_out,
                n_labels_flipped=n_flipped,
                determinism_verified=True,
                cache_invalidated=True,
                scoring_labels_sealed=True,
                held_out_scores_bit_exact=cmp["scores_bit_exact"],
                held_out_scores_max_abs_diff=cmp["max_abs_diff"],
                n_scores_changed=cmp["n_scores_changed"],
                thresholds_changed=cmp["thresholds_changed"],
                n_eligibility_changed=cmp["n_eligibility_changed"],
                n_abstentions_changed=cmp["n_abstentions_changed"],
                n_decisions_changed=cmp["n_decisions_changed"],
                changed_unit_ids=cmp["changed_unit_ids"],
                action_transitions=cmp["action_transitions"],
                first_affected_stage=cmp["first_affected_stage"],
                stage_diffs=cmp["stage_diffs"],
                numeric_atol=numeric_atol,
                summary=summary,
            ),
            trace_base_1,
        )

    return (
        LeakageCanaryResult(
            status=CheckStatus.PASS,
            code="PASS",
            held_out_group=held_out_group,
            n_held_out_units=n_held_out,
            n_labels_flipped=n_flipped,
            determinism_verified=True,
            cache_invalidated=True,
            scoring_labels_sealed=True,
            held_out_scores_bit_exact=True,
            held_out_scores_max_abs_diff=0.0,
            n_scores_changed=0,
            thresholds_changed={},
            n_eligibility_changed=0,
            n_abstentions_changed=0,
            n_decisions_changed=0,
            changed_unit_ids=[],
            action_transitions={},
            first_affected_stage=None,
            stage_diffs=cmp["stage_diffs"],
            numeric_atol=numeric_atol,
            summary=(
                f"PASS on {held_out_group!r}: flipping {n_flipped} held-out binary "
                "labels left all held-out scores, thresholds, eligibility masks, "
                "abstentions, and final actions bit-exact invariant (0 changes)."
            ),
        ),
        trace_base_1,
    )


def run_leakage_canary(
    df: pd.DataFrame,
    pipeline_fn: PipelineCallable,
    *,
    group_col: str,
    held_out_group: str,
    label_col: str = "y_dest",
    binary_mask_col: str | None = "is_bin",
    numeric_atol: float = 1e-12,
) -> LeakageCanaryResult:
    """Execute the G4 held-out label-flip leakage canary on ``pipeline_fn``."""
    result, _ = run_leakage_canary_with_trace(
        df,
        pipeline_fn,
        group_col=group_col,
        held_out_group=held_out_group,
        label_col=label_col,
        binary_mask_col=binary_mask_col,
        numeric_atol=numeric_atol,
    )
    return result
