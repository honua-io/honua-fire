"""Reconcile E1 per-fire budget counts from the aligned metric rows."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from honua_fire.contracts import EvaluationContract, sha256_canonical
from honua_fire.metrics.typed_metrics import PairedClusterBootstrapResult

TOP20 = "top_20pct_per_fire_ceil_N_div_5_tie_split"
TOP100 = "top_100_fixed_count_per_fire"


def e1_truth_hash(keys: Iterable[str], sizes: Iterable[int], destroyed: Iterable[int]) -> str:
    """Bind each fire to its own population and losses, including fire order."""
    return sha256_canonical(
        [[str(key), int(n), int(d)] for key, n, d in zip(keys, sizes, destroyed, strict=True)]
    )


def coverage_summary(n_fires: int, delta: float, extra: float, day: int | None = None) -> str:
    prefix = "" if day is None else f"day+{day} | "
    budget = "top20" if day is None else "top100"
    return (
        f"{prefix}n_fires={n_fires} | delta_auroc={delta:+.4f} "
        f"| extra_destroyed_{budget}={extra:+.1f}"
    )


def _validated_budget_rows(
    df: pd.DataFrame, contract: EvaluationContract, errors: list[str]
) -> np.ndarray | None:
    """Validate one row per fire before deriving inspection slots and capture bounds."""
    columns = [
        "n_structures",
        "n_destroyed",
        "candidate_found",
        "baseline_found",
        "candidate_value",
        "baseline_value",
    ]
    if not {"unit_id", "cluster_id", *columns}.issubset(df.columns):
        errors.append("E1 aligned_rows.csv lacks required per-fire budget fields.")
        return None
    if not df["unit_id"].is_unique or not df["cluster_id"].equals(df["unit_id"]):
        errors.append("E1 requires one cluster per distinct fire.")
        return None
    values = df[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values[:, 4:] < 0) | (values[:, 4:] > 1)).any():
        errors.append("E1 requires finite budget inputs and AUROCs in [0, 1].")
        return None
    n, d = values[:, :2].T
    if ((n % 1 != 0) | (d % 1 != 0) | (n <= 0) | (d < 0) | (d > n)).any():
        errors.append(
            "E1 population counts must be nonnegative integers with 0 <= destroyed <= total."
        )
        return None
    if e1_truth_hash(df["unit_id"], n, d) != contract.population.truth_hash:
        errors.append("E1 per-fire population counts diverged from contract.population.truth_hash.")
    return values[:, :4].T


def _expected_budget_metrics(
    cand: np.ndarray,
    base: np.ndarray,
    day: int | None,
    bootstrap: PairedClusterBootstrapResult,
) -> dict[str, Any]:
    cand_sum, base_sum = float(cand.sum()), float(base.sum())
    extra = round(cand_sum - base_sum, 2)
    expected: dict[str, Any] = {}
    if day is None:
        expected.update(
            candidate_destroyed_found=round(cand_sum, 2),
            comparator_destroyed_found=round(base_sum, 2),
            additional_destroyed_in_budget=extra,
            directional_ci_low_gt_zero=bool(
                bootstrap.oriented_ci_low is not None and bootstrap.oriented_ci_low > 0
            ),
        )
    else:
        expected["additional_destroyed_in_budget_top100"] = extra
    if bootstrap.native_diff is not None:
        expected["coverage_summary"] = coverage_summary(
            len(cand), round(bootstrap.native_diff, 6), extra, day
        )
    return expected


def verify_e1_budget_rows(
    df: pd.DataFrame,
    contract: EvaluationContract,
    bootstrap: PairedClusterBootstrapResult,
    metrics: dict[str, Any],
    errors: list[str],
) -> None:
    """Check totals and feasible captures. L2 rows cannot establish individual rankings."""
    counts = _validated_budget_rows(df, contract, errors)
    if counts is None:
        return
    n, d, cand, base = counts
    budget = contract.decision.operating_budget
    horizon = contract.time_and_geography.horizon
    if budget == TOP20 and horizon == "retrospective_clear_scene":
        slots = (n + 4) // 5
        day = None
    elif budget == TOP100 and horizon in {"day_plus_3", "day_plus_7", "day_plus_14", "day_plus_30"}:
        slots = np.minimum(n, 100)
        day = int(horizon.removeprefix("day_plus_"))
    else:
        errors.append("E1 operating budget and horizon are incompatible.")
        return
    thresholds = contract.decision.thresholds
    threshold_ok = (
        thresholds.get("top_20pct_fraction") == 0.2
        if day is None
        else thresholds.get("fixed_count_k") == 100
    )
    if (
        not threshold_ok
        or contract.decision.tie_rule != "fractional_tie_splitting_at_budget_boundary"
    ):
        errors.append("E1 thresholds or tie rule inconsistent with the declared per-fire budget.")
        return
    # Fractional tie splitting allows non-integral captures at the boundary.
    lower, upper = np.maximum(0, slots + d - n), np.minimum(d, slots)
    for found in (cand, base):
        if ((found < lower - 1e-9) | (found > upper + 1e-9)).any():
            errors.append("E1 destroyed counts impossible for the declared per-fire budget.")
            return

    expected = _expected_budget_metrics(cand, base, day, bootstrap)
    for key, value in expected.items():
        if type(metrics.get(key)) is not type(value) or metrics[key] != value:
            errors.append(
                f"E1 {key} diverged from aligned_rows.csv: stored={metrics.get(key)}, expected={value}."
            )
